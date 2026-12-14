"""cli — `freecloud` 진입점.

  freecloud run job.yaml [--once] [--providers a,b] [--dry-run] [--quiet]
  freecloud logs job.yaml        # 커널 상태 + diag/로그 꼬리 + 산출물 회수
  freecloud providers            # 등록된 provider + probe 상태
  freecloud status               # 쿨다운 스냅샷
  freecloud clouds               # 지원/후보 무료 클라우드 카탈로그
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

from . import registry, state
from .job import Job
from . import orchestrator


#: 실패 로그를 얼마나 보여줄지. 40줄이면 대개 Traceback 전체가 들어온다.
LOG_TAIL_LINES = 40


def print_attempt_details(result: dict, lines: int = LOG_TAIL_LINES) -> None:
    """실패한 attempt 마다 provider·status·error_class·reason + 로그 꼬리를 찍는다.

    결함 C(docs/IMPROVEMENTS_2026-09-23.md §0): 예전 CLI 는
    `→ ok=False UNKNOWN 미분류 오류 — …` 한 줄만 찍었고, 실제 원인(커널 Traceback)이
    담긴 `RunResult.log_tail` 은 반환 dict 안에서 잠자고 있었다. 사람이 원인을 보려면
    `kaggle kernels output` 을 손으로 받아야 했다 — 그건 도구가 할 일이다.
    """
    for a in result.get("attempts") or []:
        if a.get("ok"):
            continue
        print(f"\n--- [{a.get('provider')}] status={a.get('status', '?')} "
              f"error_class={a.get('error_class') or '-'} ---")
        print(f"  reason: {a.get('reason', '')}")
        if a.get("artifacts_dir"):
            print(f"  artifacts: {a['artifacts_dir']}")
        tail = (a.get("log_tail") or "").rstrip().splitlines()
        for ln in tail[-lines:]:
            print(f"  | {ln}")


def _cmd_run(args) -> int:
    job = Job.load(args.job)
    if args.providers:
        job.providers = [p.strip() for p in args.providers.split(",") if p.strip()]
    order = job.providers or registry.DEFAULT_ORDER
    if args.dry_run:
        print(json.dumps({"job": job.name, "providers": order,
                          "checkpoint_repo": job.checkpoint_repo,
                          "max_runtime_s": job.max_runtime_s}, ensure_ascii=False, indent=2))
        return 0
    if not args.no_interactive:
        from . import auth
        auth.ensure_for_job(job, order, interactive=True)  # cloudflare 스타일 온디맨드 로그인
    try:
        result = orchestrator.run(job, once=args.once, max_rounds=args.rounds)
    except Exception as e:
        # 오케스트레이터가 예외로 죽어도 결과 파일은 반드시 남긴다 — 없으면 부른 쪽은
        # "결과 없음"만 보고, 원격에서 도는 커널을 실패로 단정한다(2026-12-13 실측).
        # 어디서 터졌는지 모르므로 원격이 살아 있을 수 있다고 알린다(remote_alive).
        import traceback
        tb = traceback.format_exc()
        print(f"[orch] 예외로 중단({type(e).__name__}: {e})\n{tb}", flush=True)
        reason = (f"PROVIDER_CRASH: 오케스트레이터 예외({type(e).__name__}: {e}) — 원격 세션이 "
                  f"살아 있을 수 있다. `fcc logs {args.job}` 로 확인.")
        result = dict(ok=False, provider=None, remote_alive=True, reason=reason,
                      attempts=[dict(provider="(orchestrator)", ok=False, status="error",
                                     reason=reason, log_tail=tb[-1200:],
                                     error_class="PROVIDER_CRASH", remote_alive=True)])
    # 소비자(예: Laibrio run_fcc)가 stdout 을 흘려보내도 결과를 읽을 수 있게 파일로도 쓴다 —
    # detached/timeout(커널이 떴다는 증거) 과 LOGIN_REQUIRED/AUTH(커널이 못 떴다)를 구분해
    # 헛대기(wait-final 13h)를 막는다(설계 §5).
    if getattr(args, "result_json", None):
        try:
            with open(args.result_json, "w", encoding="utf-8") as f:
                json.dump(result, f, ensure_ascii=False, indent=2)
        except Exception as e:
            print(f"[warn] --result-json 쓰기 실패({type(e).__name__}): {args.result_json}", flush=True)
    print("\n===== RESULT =====")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if not args.quiet:
        print_attempt_details(result)
    for a in result.get("attempts") or []:
        if a.get("ok") and a.get("artifacts_dir"):
            print(f"\n산출물: {a['artifacts_dir']}")
    if result.get("detached"):
        # 실패가 아니라 '분리' — 원격 커널은 계속 돌며 checkpoint_repo 로 push 중.
        # 종료코드는 0/1 두 값뿐이라 1 을 유지하되(완료 아님), 마지막 줄로 분명히 알린다.
        print(f"\n⏳ [detached] 커널 계속 실행 중 — 산출물은 checkpoint_repo"
              f"({job.checkpoint_repo}) 에서 회수. 상태: `fcc logs {args.job}`", flush=True)
    return 0 if result["ok"] else 1


def _job_for_logs(target: str) -> Job:
    """`fcc logs <job.yaml|name>` 인자 해석.

    파일이면 그대로 로드하고, 아니면 이름만 받은 것으로 본다(커널 slug 계산에는
    job.name 하나면 충분하다 — 실행을 다시 하지 않으므로 entrypoint 는 비워둔다).
    """
    if os.path.isfile(target):
        return Job.load(target)
    return Job(name=target, entrypoint="")


def _cmd_logs(args) -> int:
    """Kaggle 커널의 상태 + 산출물(diag.txt 포함)을 받아 로그 꼬리를 보여준다(결함 C).

    run 이 이미 끝난 뒤에도, 혹은 다른 창에서 도는 중에도 원인을 볼 수 있어야 한다.
    """
    from .providers.kaggle import KaggleProvider, _UTF8

    job = _job_for_logs(args.job)
    prov = KaggleProvider()
    if not prov._user():
        print("Kaggle 인증 없음 — `kaggle auth login` 후 다시 시도하세요.")
        return 1
    kid = prov.kernel_id(job)
    print(f"kernel: {kid}")
    _, st = prov._sh(["kaggle", "kernels", "status", kid], 60, _UTF8)
    print(f"status: {(st or '').strip()}")

    adir, diag = prov.fetch_outputs(job, kid)
    print(f"artifacts: {adir}")
    files = sorted(os.path.relpath(p, adir)
                   for p in glob.glob(os.path.join(adir, "**", "*"), recursive=True)
                   if os.path.isfile(p))
    print(f"files({len(files)}): {', '.join(files[:20]) or '(없음)'}")
    if diag:
        print(f"\n--- diag.txt (마지막 {args.lines}줄) ---")
        for ln in diag.rstrip().splitlines()[-args.lines:]:
            print(f"  | {ln}")
    else:
        print("\n(diag.txt 없음 — 커널이 아직 안 돌았거나 부팅 전에 죽었다.)")
    return 0


def _cmd_providers(args) -> int:
    for name in registry.available_names():
        prov = registry.get(name)
        pr = prov.probe()
        mark = "OK " if pr.available else "-- "
        print(f"{mark}{name:10} {prov.capabilities.get('gpu','?'):12} {pr.reason}")
    return 0


def _cmd_status(args) -> int:
    snap = state.snapshot()
    if not snap:
        print("쿨다운 없음 — 모든 provider 시도 가능.")
    else:
        print(json.dumps(snap, ensure_ascii=False, indent=2))
    return 0


def _cmd_clouds(args) -> int:
    from .catalog import CATALOG, render
    print(render(CATALOG))
    return 0


def _cmd_kaggle_login(args) -> int:
    """Kaggle 로그인 상태 저장(kaggle-ui/T4x2 자동화 선행 1회)."""
    from .providers.kaggle_ui import save_login_state
    save_login_state()
    return 0


def _cmd_kaggle_stop(args) -> int:
    """freecloud kaggle-stop <user/slug> — 실행 중 커널을 UI Stop 버튼으로 중지."""
    from .providers.kaggle_ui import stop_running_session
    ref = (args.kernel or "").strip()
    parts = ref.split("/", 1)
    if len(parts) != 2 or not parts[0].strip() or not parts[1].strip():
        print(f"[FAIL] 'user/slug' 형식이 아님: {ref!r} "
              f"(예: benedictarthur/freecloud-laibrio-gemma4)")
        return 1
    ok, why = stop_running_session(parts[0].strip(), parts[1].strip())
    print(("[OK] " if ok else "[FAIL] ") + f"{ref}: {why}")
    return 0 if ok else 1


def _hf_token():
    from . import secrets
    return secrets.get("HF_TOKEN") or secrets.get("HUGGINGFACE_TOKEN")


def _cmd_ckpt_status(args) -> int:
    """fcc ckpt status <repo> — 저장소 LFS 사용량·보존/고아 현황(읽기전용)."""
    from . import hf_storage
    try:
        rep = hf_storage.storage_report(args.repo, _hf_token())
    except Exception as e:
        # 네트워크/권한/미설치 등으로 조회가 터져도 트레이스백을 그대로 쏟지 않고
        # 사람이 읽을 한 줄로 정리해 1 로 종료한다(읽기전용이라 부작용 없음).
        print(f"[FAIL] ckpt status 조회 실패({type(e).__name__}): {str(e)[:120]}")
        return 1
    print(f"repo: {rep.repo}")
    print(f"  LFS 사용: {hf_storage.human(rep.used_bytes)}  ({rep.lfs_count} files)")
    print(f"  보존   : {rep.keep_count}개  {hf_storage.human(rep.keep_bytes)}")
    print(f"  고아   : {rep.orphan_count}개  {hf_storage.human(rep.orphan_bytes)}")
    if rep.orphan_count:
        print(f"  → 청소(수동): `fcc ckpt squash {args.repo}`")
    print("  ※ usedStorage 지표는 반영에 수 분 지연이 있습니다.")
    return 0


def _cmd_ckpt_squash(args) -> int:
    """fcc ckpt squash <repo> — main 히스토리 축약 + 고아 LFS 영구삭제(되돌릴 수 없음).

    흐름: 계획 출력 → 확인(비TTY 는 --yes 필수) → super_squash(옵션) → 고아 prune → 검증.
    """
    from . import hf_storage
    repo, tok = args.repo, _hf_token()
    min_age_s = int(args.min_age_min) * 60
    keep_revs = tuple(args.keep_revision or ())

    plan = hf_storage.prune_orphans(repo, tok, min_age_s=min_age_s, dry_run=True,
                                    keep_revisions=keep_revs)
    print(f"[plan] repo={repo}")
    if plan.aborted:
        print(f"  보존집합 문제 → 아무것도 삭제하지 않습니다(fail-closed): {plan.detail}")
        return 1
    print(f"  보존 LFS {plan.kept_count}개 / 삭제대상 고아 {plan.deleted_count}개"
          f"({hf_storage.human(plan.deleted_bytes)}) / 최근<{args.min_age_min}분 제외 {plan.skipped_recent}개")
    if keep_revs:
        print(f"  추가 보존 리비전(--keep-revision): {', '.join(keep_revs)}")
    print(f"  squash : {'건너뜀(--no-squash)' if args.no_squash else 'main 히스토리 1커밋으로 축약'}")
    if not args.no_squash:
        # squash 는 main 에 'fcc squash' 커밋을 하나 만든다 → 무진행 워치독이 이를 한 번
        # '진행'으로 오인한다. 실행 중인 학습이 있으면 squash 를 미루라고 경고한다.
        print("  ⚠ 경고: squash 는 main 에 커밋을 남겨 무진행 워치독이 한 번 '진행'으로 오인합니다. "
              "실행 중인 학습이 있으면 squash 하지 말고 끝난 뒤 돌리세요(--no-squash 로 고아만 삭제 가능).")

    if args.dry_run:
        print("[dry-run] 쓰기/삭제 없음 — 계획만 출력했습니다.")
        return 0

    if not args.yes:
        if not sys.stdin.isatty():
            print("[거부] 비대화형에서는 --yes 가 필요합니다(계획만 보려면 --dry-run).")
            return 1
        ans = input("진행할까요? 되돌릴 수 없습니다 [y/N] ").strip().lower()
        if ans != "y":
            print("취소됨.")
            return 1

    if not args.no_squash:
        hf_storage.super_squash(repo, tok)
        print("[squash] main 히스토리 축약 완료.")
    pr = hf_storage.prune_orphans(repo, tok, min_age_s=min_age_s, keep_revisions=keep_revs)
    if pr.aborted:
        print(f"[중단] {pr.detail}")
        return 1
    print(f"[delete] 고아 {pr.deleted_count}개 / {hf_storage.human(pr.deleted_bytes)} 영구삭제.")
    print("※ usedStorage 지표 반영에는 수 분 지연이 있습니다.")
    return 0


def _cmd_login(args) -> int:
    """freecloud login <provider> — 사이트별 최초 1회 로그인/토큰 등록."""
    from . import auth
    auth.login(args.provider)
    return 0


def _cmd_auth(args) -> int:
    """freecloud auth — 모든 인증 상태(계정/토큰/세션) 한눈에."""
    from . import auth, secrets
    for s in auth.status_all():
        mark = "OK " if s.ok else "-- "
        print(f"{mark}{s.provider:12} {s.detail}")
    stored = secrets.names()
    if stored:
        print("\n저장된 시크릿(이름만):", ", ".join(stored))
    return 0


def _force_utf8_io() -> None:
    """출력을 UTF-8 로 고정한다(윈도우 cp949 회피).

    왜: 출력이 파일/파이프로 갈 때 윈도우 파이썬은 cp949 로 쓴다 → '—' 같은 글자 하나에
    print 가 UnicodeEncodeError 로 죽고, 커널은 Kaggle 에서 도는데 감시(run)만 사라진다
    (2026-12-13 실측: kaggle_ui 의 'UI 커밋 실패 —' 줄). 자식 프로세스도 같은 규칙을 쓰게
    환경변수로 넘긴다(_sh 가 그 출력을 UTF-8 로 읽는다).
    """
    os.environ.setdefault("PYTHONUTF8", "1")
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass  # reconfigure 가 없는 스트림(교체된 stdout 등)은 그대로 둔다.


def main(argv=None) -> int:
    _force_utf8_io()
    # 구버전(cwd 상대)에 남은 로그인·시크릿·쿨다운을 사용자 전역으로 1회 승격.
    # 안 하면 예전 디렉토리에서 만든 로그인이 고아가 된다. 옮길 게 없으면 조용히 지나간다.
    try:
        from . import paths
        paths.migrate_legacy()
    except Exception:
        pass  # 마이그레이션 실패가 CLI 자체를 막지는 않게 한다.

    ap = argparse.ArgumentParser(prog="fcc",
                                 description="무료(비중국) 클라우드 GPU 페일오버 오케스트레이터")
    sub = ap.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="job.yaml 실행(페일오버)")
    r.add_argument("job")
    r.add_argument("--once", action="store_true", help="첫 실패로 종료(페일오버 안 함)")
    r.add_argument("--providers", help="시도 순서 덮어쓰기(쉼표)")
    r.add_argument("--rounds", type=int, default=3, help="전체 순회 최대 라운드")
    r.add_argument("--dry-run", action="store_true", help="계획만 출력")
    r.add_argument("--no-interactive", action="store_true",
                   help="온디맨드 로그인 프롬프트 끔(CI/무인)")
    r.add_argument("--quiet", action="store_true",
                   help="실패 상세(error_class/reason/로그 꼬리) 출력 끔")
    r.add_argument("--result-json", metavar="PATH",
                   help="결과 dict(JSON)를 이 파일에도 쓴다(소비자가 detached/LOGIN_REQUIRED 를 구분)")
    r.set_defaults(fn=_cmd_run)

    lo = sub.add_parser("logs", help="Kaggle 커널 상태 + 산출물/로그 꼬리")
    lo.add_argument("job", help="job.yaml 경로 또는 job 이름")
    lo.add_argument("--lines", type=int, default=LOG_TAIL_LINES,
                    help=f"보여줄 로그 줄 수(기본 {LOG_TAIL_LINES})")
    lo.set_defaults(fn=_cmd_logs)

    sub.add_parser("providers", help="provider probe 상태").set_defaults(fn=_cmd_providers)
    sub.add_parser("status", help="쿨다운 스냅샷").set_defaults(fn=_cmd_status)
    sub.add_parser("clouds", help="무료 클라우드 카탈로그").set_defaults(fn=_cmd_clouds)
    sub.add_parser("kaggle-login", help="Kaggle 로그인 저장(kaggle-ui/T4x2용, 1회)"
                   ).set_defaults(fn=_cmd_kaggle_login)

    ks = sub.add_parser("kaggle-stop", help="실행 중 Kaggle 커널 UI Stop(user/slug)")
    ks.add_argument("kernel", help="user/slug (예: benedictarthur/freecloud-laibrio-gemma4)")
    ks.set_defaults(fn=_cmd_kaggle_stop)

    ck = sub.add_parser("ckpt", help="체크포인트 저장소 용량 위생(status/squash)")
    cksub = ck.add_subparsers(dest="ckcmd", required=True)
    cks = cksub.add_parser("status", help="LFS 사용량·고아 현황(읽기전용)")
    cks.add_argument("repo", help="HF repo id (예: user/myjob-ckpt)")
    cks.set_defaults(fn=_cmd_ckpt_status)
    cksq = cksub.add_parser("squash", help="main 히스토리 축약 + 고아 LFS 영구삭제")
    cksq.add_argument("repo", help="HF repo id")
    cksq.add_argument("--dry-run", action="store_true", help="계획만 출력(쓰기/삭제 0)")
    cksq.add_argument("--yes", action="store_true", help="확인 생략(비대화형 필수)")
    cksq.add_argument("--no-squash", action="store_true", help="squash 없이 고아만 삭제")
    cksq.add_argument("--min-age-min", type=int, default=60,
                      help="이 분 이내 push 된 블롭은 보존(기본 60)")
    cksq.add_argument("--keep-revision", action="append", metavar="REV",
                      help="보존할 추가 리비전(브랜치/태그/커밋 sha). 반복 지정 가능 "
                           "(job 의 checkpoint_keep_revisions 와 동일 역할)")
    cksq.set_defaults(fn=_cmd_ckpt_squash)

    lg = sub.add_parser("login", help="provider 로그인/토큰 등록(1회)")
    lg.add_argument("provider", help="huggingface|kaggle|colab|modal|lightning|saturn|kaggle-ui")
    lg.set_defaults(fn=_cmd_login)

    sub.add_parser("auth", help="인증 상태 한눈에").set_defaults(fn=_cmd_auth)

    args = ap.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
