"""감시가 죽어도 결과는 남는다 + 대기열 한도(max_queue_s) — 2026-12-13 윈도우 실측 수리.

실측: `fcc run` 이 push **뒤**에 print 한 줄의 cp949 인코딩 오류로 죽었다. 커널은 Kaggle 에서
3시간 학습을 끝냈는데, 부른 쪽은 결과 파일이 없어 "커널 종료(결과 없음)"으로 실패 처리했다.
  · 출력은 어디로 가든 UTF-8(cli._force_utf8_io) — 그 예외 자체를 없앤다.
  · provider 예외는 PROVIDER_CRASH(remote_alive) 결과로 바뀐다(orchestrator._safe_run).
  · 오케스트레이터가 죽어도 --result-json 은 쓴다(cli._cmd_run).
  · job.yaml 의 max_queue_s · queue_limit_action 을 읽고, queued 로만 오래 머문 커널을 멈춘다.
kaggle CLI·네트워크·브라우저 0 — `_sh`·`time`·`stop_kernel` 만 몽키패치한다.
"""
from __future__ import annotations

import io
import json
import subprocess
import sys

import pytest

from freecloud import cli, orchestrator, registry, state
from freecloud.errors import ABORT, FAILOVER, classify
from freecloud.job import Job
from freecloud.providers import kaggle as K
from freecloud.providers.base import Provider, Probe, RunResult
from freecloud.providers.kaggle import KaggleProvider

QUEUED = 'someone/freecloud-q has status "KernelWorkerStatus.QUEUED"'
RUNNING = 'someone/freecloud-q has status "KernelWorkerStatus.RUNNING"'


# ── 출력 인코딩 ─────────────────────────────────────────────────────────────
def test_force_utf8_io_makes_cp949_stream_accept_em_dash(monkeypatch):
    raw = io.BytesIO()
    stream = io.TextIOWrapper(raw, encoding="cp949")        # 윈도우에서 파일로 리다이렉트된 stdout
    with pytest.raises(UnicodeEncodeError):
        stream.write("UI 커밋 실패 — 중지")
        stream.flush()
    stream = io.TextIOWrapper(io.BytesIO(), encoding="cp949")
    monkeypatch.setattr(sys, "stdout", stream)
    monkeypatch.setattr(sys, "stderr", stream)
    monkeypatch.delenv("PYTHONUTF8", raising=False)
    monkeypatch.delenv("PYTHONIOENCODING", raising=False)
    cli._force_utf8_io()
    stream.write("UI 커밋 실패 — 중지")
    stream.flush()
    assert stream.encoding == "utf-8"
    import os
    assert os.environ["PYTHONUTF8"] == "1" and os.environ["PYTHONIOENCODING"] == "utf-8"


def test_sh_reads_child_output_as_utf8():
    """자식의 UTF-8 출력을 로캘(cp949)로 읽다 죽지 않는다 — 깨진 바이트는 바꿔 읽는다."""
    code = "import sys; sys.stdout.buffer.write('가 — 나'.encode('utf-8') + b'\\xff')"
    rc, out = Provider._sh([sys.executable, "-c", code], 60)
    assert rc == 0 and "가 — 나" in out


# ── provider 예외 → PROVIDER_CRASH ──────────────────────────────────────────
class _Boom(Provider):
    def __init__(self, name="boom"):
        self.name = name
        self.capabilities = {"gpu": "T4", "vram_gb": 16, "headless": True}
        self.calls = 0

    def probe(self):
        return Probe(True, "")

    def run(self, job):
        self.calls += 1
        raise UnicodeEncodeError("cp949", "—", 0, 1, "illegal multibyte sequence")


class _Ok(Provider):
    def __init__(self, name="ok"):
        self.name = name
        self.capabilities = {"gpu": "T4", "vram_gb": 16, "headless": True}
        self.calls = 0

    def probe(self):
        return Probe(True, "")

    def run(self, job):
        self.calls += 1
        return RunResult(True, "done", "ok")


def _wire(monkeypatch, mapping, order):
    monkeypatch.setattr(registry, "get", lambda n: mapping[n])
    monkeypatch.setattr(registry, "DEFAULT_ORDER", order)
    for n in order:
        state.clear_cooldown(n)


def test_provider_exception_becomes_provider_crash_and_stops(monkeypatch):
    a, b = _Boom("a"), _Ok("b")
    _wire(monkeypatch, {"a": a, "b": b}, ["a", "b"])
    res = orchestrator.run(Job(name="t", entrypoint="python x.py"), max_rounds=3)
    assert res["ok"] is False and res["remote_alive"] is True
    last = res["attempts"][-1]
    assert last["error_class"] == "PROVIDER_CRASH" and last["remote_alive"] is True
    assert "UnicodeEncodeError" in last["reason"] and "Traceback" in last["log_tail"]
    assert a.calls == 1                      # 재시도 없음
    assert b.calls == 0                      # 다른 provider 를 띄우지 않는다(이중 세션 방지)
    assert state.cooldown_remaining("a") == 0


def test_provider_crash_classifies_as_abort_not_transient():
    d = classify("PROVIDER_CRASH: [kaggle-ui] run 중 예외(TimeoutError: timeout 403)")
    assert (d.error_class, d.action, d.cooldown_s) == ("PROVIDER_CRASH", ABORT, 0)


def test_cli_writes_result_json_even_when_orchestrator_raises(monkeypatch, tmp_path, capsys):
    yml = tmp_path / "job.yaml"
    yml.write_text('name: demo\nentrypoint: "python x.py"\n', encoding="utf-8")
    out_json = tmp_path / "result.json"

    def boom(*a, **k):
        raise RuntimeError("안에서 터짐")
    monkeypatch.setattr(orchestrator, "run", boom)
    rc = cli.main(["run", str(yml), "--no-interactive", "--result-json", str(out_json)])
    assert rc == 1
    res = json.loads(out_json.read_text(encoding="utf-8"))
    assert res["ok"] is False and res["remote_alive"] is True
    assert res["attempts"][-1]["error_class"] == "PROVIDER_CRASH"
    assert "안에서 터짐" in res["reason"]
    assert "===== RESULT =====" in capsys.readouterr().out


# ── job.yaml: max_queue_s · queue_limit_action ──────────────────────────────
def _yaml(tmp_path, extra=""):
    p = tmp_path / "job.yaml"
    p.write_text('name: q\nentrypoint: "python x.py"\n' + extra, encoding="utf-8")
    return str(p)


def test_job_loads_queue_keys_and_defaults(tmp_path):
    job = Job.load(_yaml(tmp_path))
    assert (job.max_queue_s, job.queue_limit_action) == (21600, "failover")
    job = Job.load(_yaml(tmp_path, "max_queue_s: 3600\nqueue_limit_action: wait\n"))
    assert (job.max_queue_s, job.queue_limit_action) == (3600, "wait")


@pytest.mark.parametrize("extra", ["queue_limit_action: explode\n", "max_queue_s: -1\n",
                                   'max_queue_s: "1h"\n', "max_queue_s: true\n"])
def test_job_rejects_bad_queue_values(tmp_path, extra):
    with pytest.raises(ValueError):
        Job.load(_yaml(tmp_path, extra))


def test_dry_run_accepts_queue_keys(tmp_path, capsys):
    """seed_collector 는 `run --dry-run` 으로 '이 키를 아는 판인가'를 묻는다 → rc 0 이어야 한다."""
    rc = cli.main(["run", _yaml(tmp_path, "max_queue_s: 3600\nqueue_limit_action: failover\n"),
                   "--dry-run"])
    assert rc == 0 and '"job": "q"' in capsys.readouterr().out


# ── 폴링: 대기열 한도 ───────────────────────────────────────────────────────
def _provider(monkeypatch, statuses, stop=(True, "멈춤")):
    """statuses: 폴마다 돌려줄 상태문(마지막 것은 반복). 시계는 sleep 할 때만 흐른다."""
    clock = {"t": 1_000_000.0}
    monkeypatch.setattr(K.time, "time", lambda: clock["t"])
    monkeypatch.setattr(K.time, "sleep", lambda s: clock.__setitem__("t", clock["t"] + s))
    monkeypatch.setattr(K, "latest_checkpoint_title", lambda repo: "")
    p = KaggleProvider()
    monkeypatch.setattr(p, "_user", lambda: "someone")
    seq = list(statuses)
    polls: list[str] = []
    stops: list[str] = []

    def fake_sh(cmd, timeout, env=None, cwd=None):
        if cmd[:3] == ["kaggle", "kernels", "status"]:
            st = seq.pop(0) if len(seq) > 1 else seq[0]
            polls.append(st)
            return 0, st
        return 0, "ok"
    monkeypatch.setattr(p, "_sh", fake_sh)
    monkeypatch.setattr(p, "stop_kernel", lambda kid: (stops.append(kid), stop)[1])
    return p, polls, stops


def _job(**kw):
    d = dict(name="q", entrypoint="python x.py", max_runtime_s=600, max_queue_s=300)
    d.update(kw)
    return Job(**d)


def test_queue_limit_failover_stops_kernel(monkeypatch, capsys):
    p, polls, stops = _provider(monkeypatch, [QUEUED])
    res = p._poll_and_fetch(_job(), work="/unused")
    assert (res.ok, res.status, res.error_class) == (False, "quota", "QUEUE_LIMIT")
    assert res.pushed is True and res.remote_alive is False
    assert stops == ["someone/freecloud-q"]
    assert len(polls) == 5                               # 60s × 5 = 300s 에서 끊는다
    assert "대기열 한도 300s 초과" in capsys.readouterr().out
    d = classify(res.error_class + " " + res.reason + " " + res.log_tail)
    assert (d.error_class, d.action) == ("QUEUE_LIMIT", FAILOVER) and d.cooldown_s > 0


def test_queue_limit_stop_failure_marks_remote_alive(monkeypatch):
    p, _, _ = _provider(monkeypatch, [QUEUED], stop=(False, "못 멈춤"))
    res = p._poll_and_fetch(_job(), work="/unused")
    assert res.error_class == "QUEUE_LIMIT" and res.remote_alive is True


def test_queue_limit_wait_keeps_waiting_and_warns_once(monkeypatch, capsys):
    # queued 로만 머물면 실행 시계가 가지 않아 끝이 없다 → 12번째 폴부터 running 으로 바꾼다.
    p, polls, stops = _provider(monkeypatch, [QUEUED] * 11 + [RUNNING])
    res = p._poll_and_fetch(_job(queue_limit_action="wait", checkpoint_repo="me/ckpt"),
                             work="/unused")
    assert stops == []
    assert res.status == "detached"                      # 대기 끝 → 실행 → 폴링 상한 → 분리
    assert capsys.readouterr().out.count("queue_limit_action=wait") == 1


def test_queue_time_does_not_consume_runtime(monkeypatch):
    """대기열 4분 + 실행 상한 10분 → 폴은 14번(대기열 시간만큼 상한이 뒤로 밀린다)."""
    p, polls, _ = _provider(monkeypatch, [QUEUED] * 4 + [RUNNING])
    res = p._poll_and_fetch(_job(checkpoint_repo="me/ckpt"), work="/unused")
    assert res.status == "detached" and len(polls) == 14


def test_no_queue_limit_when_zero(monkeypatch):
    p, polls, stops = _provider(monkeypatch, [QUEUED] * 30 + [RUNNING])
    res = p._poll_and_fetch(_job(max_queue_s=0, checkpoint_repo="me/ckpt"), work="/unused")
    assert stops == [] and res.status == "detached"


def test_orchestrator_fails_over_after_queue_limit(monkeypatch):
    class _Q(Provider):
        name = "a"
        capabilities = {"gpu": "T4", "vram_gb": 16, "headless": True}

        def probe(self):
            return Probe(True, "")

        def run(self, job):
            return RunResult(False, "quota", "QUEUE_LIMIT: 대기열에서 60분 대기(한도 60분)",
                             "", "QUEUE_LIMIT", pushed=True, remote_alive=False)
    b = _Ok("b")
    _wire(monkeypatch, {"a": _Q(), "b": b}, ["a", "b"])
    res = orchestrator.run(Job(name="t", entrypoint="python x.py"), max_rounds=1)
    assert res["ok"] and res["provider"] == "b" and b.calls == 1
    assert state.cooldown_remaining("a") > 0
    state.clear_cooldown("a")
