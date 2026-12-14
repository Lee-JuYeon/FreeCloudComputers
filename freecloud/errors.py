"""errors — 중앙 오류 플레이북(단일 SSOT).

모든 provider 어댑터가 실패 로그를 여기로 넘겨 분류한다. 오류 추가는 여기 한 곳만 고치면
오케스트레이터·전 어댑터에 즉시 적용된다(무인 자가복구 일관성).

분류 결과(action)가 오케스트레이터의 다음 행동을 결정한다:
  RETRY     — 같은 provider로 재시도(일시적 네트워크 등).
  FAILOVER  — 이 provider는 지금 못 씀 → 쿨다운 걸고 다음 provider로.
  ABORT     — job 자체 결함(코드/설정 오류) → 페일오버해도 어디서도 실패. 사람 개입 필요.
  DETACH    — 폴링 상한은 넘었지만 원격 커널은 **아직 살아서** checkpoint_repo 로 push 중.
              실패가 아니다 → 쿨다운 없음, 재시도 없음, 다른 provider 시도 없음(이중 학습 방지).
"""
from __future__ import annotations

import re
from dataclasses import dataclass

RETRY = "RETRY"
FAILOVER = "FAILOVER"
ABORT = "ABORT"
DETACH = "DETACH"


@dataclass
class Diagnosis:
    error_class: str
    action: str          # RETRY | FAILOVER | ABORT | DETACH
    advice: str          # 사람이 읽을 조치
    cooldown_s: int = 0  # FAILOVER 시 이 provider를 얼마나 쉬게 할지(0=기본값 사용)


# (정규식, error_class, action, advice, cooldown_초). 위에서부터 첫 매치.
_PLAYBOOK: list[tuple[str, str, str, str, int]] = [
    # ── 분리(detached): 맨 위에 둔다 ─────────────────────────────────────────
    # 2026-09-30 실측: 커널은 4시간짜리인데 폴링 상한 5400s 에서 TIMEOUT 으로 끊고,
    # 그 문자열의 "timeout" 이 아래 TRANSIENT(RETRY)에 걸려 **같은 커널을 다시 push** 하고
    # 30분 쿨다운까지 걸었다. 커널은 멀쩡히 checkpoint 를 올리는 중이었다. 살아 있는 런은
    # 실패가 아니다 — 쿨다운 0, 재시도·페일오버 없이 그대로 둔다.
    (r"\bdetached\b",
     "DETACHED", DETACH, "폴링 상한 초과 — 원격 커널은 계속 실행 중. 산출물은 "
     "checkpoint_repo 에서 회수. 다른 provider 를 띄우면 이중 학습이 된다.", 0),

    # ── #4 무간섭 가드(2026-11-14): DETACHED **바로 아래**(순서가 계약) ───────────
    # 이 다섯은 '원격 커널이 살아 있거나(remote_alive), 페일오버로는 못 고치는' 상황이다.
    # DETACHED 다음·쿼터/인증/TRANSIENT **위**에 둬야, 새 reason 안의 '403'·'timeout' 같은
    # 낱말이 AUTH/TRANSIENT 로 새지 않는다. (새 reason 문구에 'detached' 낱말을 쓰지 않는다 —
    # 맨 위 DETACHED 에 먼저 걸리기 때문.)
    #
    # 무진행 워치독(A): 진행신호가 끊긴 커널을 stop 한 뒤 알린다. 코드/데이터 결함이라
    # 다른 provider 로 가도 같은 자리에서 멈춘다 → ABORT(쿨다운 0). stop 성공 시 remote_alive
    # =False 라 그대로 ABORT, stop 실패면 remote_alive=True 로 오케스트레이터가 멈춘다.
    (r"\bstalled\b",
     "STALLED", ABORT, "진행신호가 끊긴 커널을 중지했다 — 학습 데드락/HF 업로드 실패/OOM 좀비/"
     "데이터로더 정지 중 하나. 로그로 원인을 확인하라: `fcc logs <job>`. 멈추지 못했으면 "
     "`fcc kaggle-stop <user/slug>`.", 0),
    # push 앞 관문(#8): 같은 커널이 이미 running/queued 면 push 하면 세션이 둘이 된다.
    # 페일오버/재시도 금지 → ABORT. remote_alive=True 로 이미 돌던 세션을 보호한다.
    (r"kernel_busy",
     "KERNEL_BUSY", ABORT, "같은 커널이 이미 실행(또는 대기) 중 — push 하면 이중 세션이 된다. "
     "이미 돌던 세션을 쓰거나, 멈추려면 `fcc kaggle-stop <user/slug>`.", 0),
    # 폴링 진실(#1): 상태조회가 연속 실패해 생사 판정 불가. 원격은 살아 있을 수 있으니
    # 페일오버하지 않는다 → ABORT + remote_alive(제공자가 세팅). 사람이 로그로 확인.
    (r"poll_blind",
     "POLL_BLIND", ABORT, "커널 상태조회가 연속 실패해 생사 판정 불가 — 원격은 계속 돌 수 있다. "
     "다른 provider 를 띄우지 말고 로그로 확인하라: `fcc logs <job>`.", 0),
    # 취소 확인(cancel_acknowledged): 커널이 취소됐다 → 재시도/페일오버 무의미, ABORT.
    (r"\bcancelled\b",
     "CANCELLED", ABORT, "커널이 취소됨(cancel_acknowledged). 재실행하려면 원인 확인 후 "
     "`fcc logs <job>`.", 0),
    # provider.run 이 예외로 죽었다(2026-12-13 실측: 윈도우 cp949 출력 오류가 push **뒤**에 터져
    # 커널은 도는데 감시만 사라졌다). push 前/後 를 알 수 없으니 원격이 살아 있다고 보고
    # 멈춘다 → ABORT + remote_alive(오케스트레이터가 세팅). 다른 provider 를 띄우지 않는다.
    (r"provider_crash",
     "PROVIDER_CRASH", ABORT, "provider 실행 중 예외 — 원격 커널이 이미 떠 있을 수 있다. "
     "다른 provider 를 띄우지 말고 확인하라: `fcc logs <job>`. 멈추려면 "
     "`fcc kaggle-stop <user/slug>`.", 0),
    # 대기열 한도(job.max_queue_s): queued 로만 오래 머문 커널을 멈추고 다음 provider 로.
    # stop 에 실패하면 remote_alive=True 로 오케스트레이터가 먼저 멈춘다(이중 세션 방지).
    (r"queue_limit",
     "QUEUE_LIMIT", FAILOVER, "대기열 한도(max_queue_s) 초과 — 커널을 멈추고 다음 provider 로 "
     "넘어간다.", 1800),
    # UI 자동화 실패(preflight/commit): 브라우저 DOM 변경 등 — 다른 provider 로 넘어간다.
    # (예전엔 reason 의 'timeout' 이 TRANSIENT 로 새 같은 provider 를 재시도했다, 설계 §C1.)
    (r"ui_automation",
     "UI_AUTOMATION", FAILOVER, "브라우저 UI 자동화 실패(셀렉터/DOM 변경 가능). 다음 provider 로 "
     "넘어간다. 반복되면 `FREECLOUD_KAGGLE_HEADFUL=1` 로 눈으로 확인.", 900),

    # ── 쿼터/가용성: 다른 provider로 페일오버 ────────────────────────────────
    (r"too\s*many\s*assignments|service unavailable|503|no backend|"
     r"cannot connect to gpu|usage limit|quota (?:exceeded|exhausted)|"
     r"you have exhausted|weekly gpu|out of .*credits|"
     # kaggle-ui 쿼터 감지(에디터 페이지 텍스트 + error_class 토큰, 2026-10-16 수리):
     # 'almost out of quota' 경고나 Quota ≥30h 를 읽어 QUOTA_COOLDOWN 으로 실패시킨다.
     r"quota_cooldown|almost out of quota",
     "QUOTA_COOLDOWN", FAILOVER, "이 provider의 무료 GPU 쿼터/쿨다운. 다음 provider로 넘어감.", 3600),

    # ── stale-kernel: push 가 rc=0 이어도 새 세션을 못 띄움 → 페일오버 ──────────
    # 2026-10-08·10-16 실측: 쿼터 소진 상태에서 `kaggle kernels push` 가 rc=0 이지만
    # 새 버전/세션을 안 띄운다. 폴링이 옛 COMPLETE 를 읽어 거짓 성공으로 보고했다.
    # kaggle._push 가 push 전후 lastRunTime 변화를 확인해 못 띄웠으면 이 클래스로 실패시킨다.
    (r"stale_kernel",
     "STALE_KERNEL", FAILOVER, "push(rc=0) 가 새 세션을 못 띄움(쿼터 소진 추정). "
     "옛 COMPLETE 를 성공으로 읽지 않고 다음 provider로 페일오버.", 3600),

    (r"connection was lost|websocket|session (?:expired|died|disconnected)|"
     r"runtime disconnected|kernel (?:died|restart)",
     "SESSION_LOST", FAILOVER, "원격 세션 끊김(웹소켓 수명/유휴). 체크포인트분 회수 후 다음 provider.", 0),

    # ⚠️ 2026-09-23 실측 회귀: 예전 패턴의 맨몸 `capacity` 가 torch OOM 메시지의
    #    "GPU 0 has a total capacity of 14.56 GiB" 에 **먼저** 매치돼, CUDA OOM 을
    #    NO_SLOT(900s 쿨다운)으로 오분류했다. '슬롯 없음'을 뜻하는 표현으로 좁힌다.
    (r"no slot|all .* busy|(?:at|over|no) capacity|queue(?:d)? too long|slot .* wait",
     "NO_SLOT", FAILOVER, "무료 슬롯이 꽉 참. 다음 provider로.", 900),

    # ── kaggle-ui 브라우저 로그인 만료/부재 → 사람이 1회 재로그인(2026-10-24 수리) ──────
    # 근본원인: Kaggle 웹 세션 쿠키 __Host-KAGGLEID 수명이 14일이라, 30일짜리 CLIENT-TOKEN
    # JWT 만 보던 기존 파일검사가 16일 된 세션을 "로그인됨"으로 통과시켰다. 쿠키 파일은
    # provider 공통이라 FAILOVER/RETRY 는 쿼터·시간만 태운다 → ABORT. 쿨다운 0 이라
    # 재로그인(fcc kaggle-login) 직후 재실행이 막히지 않는다. ⚠️ TRANSIENT(timeout) 위에 둔다 —
    # 'LOGIN_REQUIRED: …셀렉터 타임아웃…' 이 TRANSIENT 로 오분류되지 않게(설계 §3·T14).
    (r"login_required",
     "LOGIN_REQUIRED", ABORT, "Kaggle 브라우저 로그인 만료/부재 → `fcc kaggle-login`"
     "(약 1분, 브라우저) 후 재실행. kaggle CLI OAuth(credentials.json)는 별개로 자동 "
     "갱신된다 — 다시 할 필요 없음.", 0),

    # ── HF 계정 저장소 한도 초과: **AUTH 바로 위**(403 이 AUTH 로 새지 않게) ──────
    # 근본(2026-10-31): ckpt push 가 403 'private storage limit reached' 로 저장만 실패했는데,
    # 그 403 이 AUTH 로 분류돼 "토큰 확인" 이라는 틀린 조언이 나갔다(헛짚음). 이건 토큰이 아니라
    # 계정 저장소가 가득 찬 것 → 사람이 청소해야 한다(ABORT, 쿨다운 0). 페일오버해도 같은 계정
    # 한도를 먹으므로 다른 provider 로 가도 소용없다.
    (r"hf_storage_full|private storage limit|storage limit reached",
     "HF_STORAGE_FULL", ABORT, "HF 계정 저장소 한도 초과(토큰 문제 아님). "
     "고아 체크포인트를 청소하세요: `fcc ckpt squash <repo>`. "
     "※ 같은 계정의 다른 비공개 저장소도 한도를 함께 먹는다.", 0),

    # ── 인증/설정: 페일오버해도 같은 결과 → 사람 개입 ────────────────────────
    (r"gated repo|401|403|unauthorized|invalid .*token|authentication|permission denied",
     "AUTH", ABORT, "인증 실패(토큰/gated repo). provider Secret·HF/Kaggle 토큰 확인 필요.", 0),
    (r"no such file|not found|modulenotfound|importerror|no module named",
     "JOB_CONFIG", ABORT, "job 코드/경로/의존성 오류. entrypoint·requirements 확인.", 0),

    # 커널은 '완료'로 끝났는데 success_glob 산출물이 0개 — 어느 provider 로 가도 똑같이
    # 빈손이다(코드가 파일을 안 만든 것). 오케스트레이터가 error_class 로 다시 분류하므로
    # 문자열 자체도 여기서 잡는다. (설계 §1.B)
    (r"no_artifact",
     "NO_ARTIFACT", ABORT, "커널은 끝났는데 success_glob 산출물이 없다 — "
     "entrypoint 가 파일을 만들지 않았다. 코드/경로 확인.", 0),
    # entrypoint 코드 예외. 아래 _is_entrypoint_error() 가 로그에서 찾아내지만,
    # 재분류 때는 error_class 문자열만 오기도 한다 → 그 경우도 ABORT 로 붙잡는다.
    (r"entrypoint_error",
     "ENTRYPOINT_ERROR", ABORT, "entrypoint 코드 예외(Traceback). 페일오버해도 "
     "같은 자리에서 죽는다 — 쿼터를 태우지 말고 코드를 고쳐라.", 0),

    # ── 리소스: 페일오버는 하되 job 조정 권고 ────────────────────────────────
    # `oom` 은 낱말 경계로 묶는다 — 없으면 "boom"·"zoom"·"loom" 이 OOM 으로 잡힌다
    # (실제로 `TypeError: boom` 짜리 로그가 OOM 으로 분류됐다).
    (r"out of memory|cuda .*out of memory|\boom\b",
     "OOM", FAILOVER, "메모리 부족. batch/max_len 축소 권고 + 다른(더 큰 VRAM) provider로.", 0),
    (r"segmentation fault|illegal instruction|cc<7|compute capability|sm_\d+ .*not",
     "ARCH_MISMATCH", FAILOVER, "GPU 아키텍처 비호환(예: P100 sm60 4bit). fp16 커널/다른 GPU provider로.", 0),

    # ── 일시적: 같은 provider 재시도 ─────────────────────────────────────────
    (r"timeout|timed out|connection reset|temporarily|rate.?limit(?:ed)?|try again",
     "TRANSIENT", RETRY, "일시적 오류. 같은 provider로 재시도.", 0),
]


# entrypoint(사용자 코드) 예외로 볼 파이썬 내장 예외 이름.
# 이 목록에 "CUDA/OOM/쿼터" 계열은 없다 — 그런 건 환경 탓이라 다른 provider 에서 살 수
# 있지만, 아래 것들은 **어느 노드로 가도 똑같이 죽는다**.
_ENTRYPOINT_EXCEPTIONS = {
    "TypeError", "ValueError", "KeyError", "AttributeError", "AssertionError",
    "IndexError", "NameError", "ZeroDivisionError", "RuntimeError", "SystemExit",
}

#: `ExceptionName` 또는 `pkg.mod.ExceptionName: message` 꼴 한 줄.
_EXC_LINE = re.compile(r"^([A-Za-z_][A-Za-z0-9_.]*)\s*(?::.*)?$")


def _is_entrypoint_error(log: str) -> bool:
    """로그에 커널 Traceback 이 있고, 그 뒤 **마지막 예외 줄**이 코드 버그 계열인가.

    결함 E(docs/IMPROVEMENTS_2026-09-23.md §0): entrypoint 가 TypeError 로 죽었는데
    UNKNOWN→FAILOVER 로 분류돼 kaggle-ui 에 30분 쿨다운이 걸리고 다음 라운드를 60초씩
    3번 돌았다. 코드 버그는 페일오버로 고쳐지지 않는다 — 쿼터·쿨다운만 태운다.
    """
    text = log or ""
    idx = text.lower().rfind("traceback (most recent call last)")
    if idx < 0:
        return False
    for line in reversed(text[idx:].splitlines()):
        line = line.strip()
        if not line or line.startswith(("File \"", "Traceback")):
            continue
        m = _EXC_LINE.match(line)
        if m:
            return m.group(1).rsplit(".", 1)[-1] in _ENTRYPOINT_EXCEPTIONS
    return False


def classify(log: str) -> Diagnosis:
    """실패 로그 텍스트 → Diagnosis. 매치 없으면 보수적으로 FAILOVER(다음 provider 시도).

    순서가 계약이다(불변조건 8): 기존 플레이북 → ENTRYPOINT_ERROR → UNKNOWN.
    같은 로그에 `CUDA out of memory` 와 Traceback 이 함께 있으면 **OOM 이 이긴다** —
    코드가 멀쩡해도 VRAM 이 작으면 죽으므로 더 큰 GPU 로 넘기는 게 맞다.
    """
    text = (log or "").lower()
    for pat, klass, action, advice, cd in _PLAYBOOK:
        if re.search(pat, text):
            return Diagnosis(klass, action, advice, cd)
    if _is_entrypoint_error(log or ""):
        return Diagnosis("ENTRYPOINT_ERROR", ABORT,
                         "entrypoint 코드 예외(Traceback). 페일오버해도 같은 자리에서 "
                         "죽는다 — 쿼터를 태우지 말고 코드를 고쳐라.", 0)
    # 미분류를 30분(1800s) 잠그는 건 과하다 — 그 사이 provider 가 멀쩡해져도 못 쓴다.
    # 300초면 '연달아 두드리기'는 막으면서 회복을 놓치지 않는다(설계 §1.E).
    return Diagnosis("UNKNOWN", FAILOVER,
                     "미분류 오류 — 다음 provider로 시도. 로그 꼬리를 errors.py 플레이북에 추가 권장.",
                     300)
