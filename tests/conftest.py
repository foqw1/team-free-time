import threading
import time
from types import SimpleNamespace

import pytest

import llm
import relay  # noqa: F401  테스트가 llm.LLM을 가짜로 바꾸기 전에 불러 둔다


class Clock:
    """llm.py가 보는 시계. 기다리라고 하면 실제로 기다리지 않고 시각만 옮긴다."""

    def __init__(self):
        self.now, self._lock = 1000.0, threading.Lock()

    def sleep(self, seconds):
        with self._lock:
            self.now += seconds
        time.sleep(0.001)  # 다른 스레드에 차례를 넘긴다


@pytest.fixture(autouse=True)
def clock(monkeypatch):
    """속도 제한은 서버 전역이라 테스트마다 새로 만든다."""
    clock = Clock()
    monkeypatch.setattr(llm, "time", SimpleNamespace(monotonic=lambda: clock.now, sleep=clock.sleep))
    monkeypatch.setattr(llm, "PACE", llm.Pace())
    for name in ("GEMINI_MAX_PER_MINUTE", "GEMINI_MAX_PARALLEL", "CLAUDE_RELAY", "CLAUDE_RELAY_MODEL"):
        monkeypatch.delenv(name, raising=False)
    return clock
