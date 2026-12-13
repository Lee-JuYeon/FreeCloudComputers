"""push 가 띄운 배치 런(queued·running)을 Active Events 패널에서 취소한다 — 가짜 page 로 로직 검증.

2026-12-14 실측: 대기열 한도에 걸려 커널을 멈추려 했는데 "Stop 컨트롤 못 찾음"으로 실패했다.
`kaggle kernels push` 의 런은 에디터의 Stop Session 버튼이 아니라 'View Active Events' 패널에
뜨고, 쿠키 동의 띠가 그 패널 토글의 클릭을 가로막고 있었다. 셀렉터 자체는 실페이지에서 확정했고
(kaggle_ui._stop_via_active_events 독스트링), 여기서는 **판정 로직**만 본다:
  · 쿠키 띠를 먼저 닫고 → 패널을 열고 → 이 커널(slug)의 런만 취소한다(남의 런은 건드리지 않는다).
  · 취소할 런이 없으면 None → 예전 경로(레이블된 Stop 버튼)로 넘어간다.
  · 눌렀는데 런이 그대로면 False(거짓 성공 금지).
"""
from __future__ import annotations

from freecloud.providers import kaggle_ui as UI


class _Loc:
    """가짜 locator — selector 사슬을 기억했다가 count/click 때 page 에 묻는다."""

    def __init__(self, page, chain):
        self.page, self.chain = page, chain

    @property
    def first(self):
        return self

    def locator(self, sel):
        return _Loc(self.page, self.chain + [sel])

    def filter(self, has=None, has_text=None):
        return _Loc(self.page, self.chain + ["has:" + has.chain[-1]])

    def _rows(self):
        """사슬에 든 li 셀렉터에 맞는, 아직 취소 안 된(StopIcon 이 있는) 런 제목들."""
        row = next((c for c in self.chain if c.startswith("li")), None)
        if row is None:
            return []
        live = [t for t in self.page.runs if t not in self.page.cancelled]
        if row == "li":
            return live
        want = row.split('"')[1]                       # 'Status for <slug>:'
        return [t for t in live if f"Status for {t}:" == want]

    def count(self):
        return len(self._rows())

    def click(self, timeout=None):
        self.page.clicks.append(" > ".join(self.chain))
        if self.chain == ['[aria-controls="active-events-panel"]']:
            if self.page.cookie_banner:
                raise TimeoutError("쿠키 띠가 클릭을 가로챔")
            if not self.page.has_panel:
                raise RuntimeError("패널 토글 없음")
            return
        if '[role="button"]' in self.chain:            # 런의 취소 버튼
            rows = self._rows()
            if not rows:
                raise RuntimeError("취소 버튼 없음")
            if self.page.cancel_works:
                self.page.cancelled.add(rows[0])
            return
        raise RuntimeError("모르는 클릭: %r" % self.chain)


class _TextLoc:
    def __init__(self, page, text):
        self.page, self.text = page, text

    @property
    def first(self):
        return self

    def click(self, timeout=None):
        if self.text == "OK, Got it." and self.page.cookie_banner:
            self.page.cookie_banner = False
            return
        raise RuntimeError("no text")


class _Page:
    def __init__(self, runs=(), cookie_banner=True, has_panel=True, cancel_works=True):
        self.runs = list(runs)
        self.cancelled: set[str] = set()
        self.cookie_banner = cookie_banner
        self.has_panel = has_panel
        self.cancel_works = cancel_works
        self.clicks: list[str] = []

    def locator(self, sel):
        return _Loc(self, [sel])

    def get_by_text(self, text, exact=False):
        return _TextLoc(self, text)

    def get_by_role(self, role, name=None, exact=False):
        class _None:
            first = property(lambda s: s)

            def count(s):
                return 0

            def click(s, timeout=None):
                raise RuntimeError("no element")
        return _None()

    def wait_for_timeout(self, ms):
        return None

    def inner_text(self, selector, timeout=None):
        return ""


def test_cancels_only_this_kernels_run_after_dismissing_cookie_banner():
    page = _Page(runs=["freecloud-mine", "freecloud-mine-onnx", "freecloud-other"])
    ok, why = UI._stop_via_active_events(page, "freecloud-mine")
    assert ok is True and "Active Events" in why
    assert page.cookie_banner is False                   # 띠를 먼저 닫았다
    assert page.cancelled == {"freecloud-mine"}          # 접두사가 같은 남의 런은 그대로


def test_stop_on_page_uses_panel_first():
    page = _Page(runs=["freecloud-mine"])
    ok, why = UI._stop_on_page(page, "freecloud-mine")
    assert ok is True and "Active Events" in why


def test_no_run_in_panel_returns_none_and_falls_back():
    page = _Page(runs=["freecloud-other"])
    assert UI._stop_via_active_events(page, "freecloud-mine")[0] is None
    ok, why = UI._stop_on_page(page, "freecloud-mine")   # 예전 경로도 못 찾음 → False + 두 사유
    assert ok is False and "Stop 컨트롤 못 찾음" in why and "취소할 런 없음" in why
    assert page.cancelled == set()


def test_panel_cannot_open_returns_none():
    ok, why = UI._stop_via_active_events(_Page(runs=["a"], has_panel=False), "a")
    assert ok is None and "못 엶" in why


def test_click_without_effect_is_failure_not_false_success():
    page = _Page(runs=["freecloud-mine"], cancel_works=False)
    ok, why = UI._stop_via_active_events(page, "freecloud-mine")
    assert ok is False and "그대로" in why


def test_page_without_locator_api_falls_back_quietly():
    class _Bare:                                         # 옛 테스트의 가짜 page(locator 없음)
        def wait_for_timeout(self, ms):
            return None
    assert UI._stop_via_active_events(_Bare(), "x")[0] is None
