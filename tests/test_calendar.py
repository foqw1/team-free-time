from datetime import datetime

import httpx
import pytest

import calendar_api
from calendar_api import SEOUL, create_calendar_event, next_times

SLOT = {"day": "수", "start": "15:00", "end": "16:30"}


@pytest.mark.parametrize("now, day", [
    (datetime(2026, 12, 22, 9, tzinfo=SEOUL), 23),
    (datetime(2026, 12, 23, 14, 59, tzinfo=SEOUL), 23),
    (datetime(2026, 12, 23, 15, 0, tzinfo=SEOUL), 30),
])
def test_next_date(now, day):
    start, end = next_times(SLOT, now)
    assert (start.day, start.hour, end.hour, end.minute) == (day, 15, 16, 30)


@pytest.mark.parametrize("status, words", [(401, "만료"), (403, "권한"), (500, "500")])
def test_errors_become_messages(monkeypatch, status, words):
    monkeypatch.setattr(calendar_api.httpx, "post", lambda *a, **k: httpx.Response(status))
    with pytest.raises(ValueError, match=words):
        create_calendar_event("t", SLOT)


def test_quota_403_is_not_reported_as_permission(monkeypatch):
    body = {"error": {"errors": [{"reason": "rateLimitExceeded"}]}}
    monkeypatch.setattr(calendar_api.httpx, "post", lambda *a, **k: httpx.Response(403, json=body))
    with pytest.raises(ValueError, match="한도"):
        create_calendar_event("t", SLOT)


def test_end_at_midnight():
    _, end = next_times({"day": "수", "start": "22:00", "end": "24:00"}, datetime(2026, 12, 23, 9, tzinfo=SEOUL))
    assert (end.day, end.hour) == (24, 0)


def test_event_body(monkeypatch):
    sent = {}

    def post(url, json, headers, timeout):
        sent.update(json)
        return httpx.Response(200, json={"htmlLink": "https://example.invalid/e"})
    monkeypatch.setattr(calendar_api.httpx, "post", post)
    assert create_calendar_event("t", SLOT).endswith("/e")
    assert sent["start"]["dateTime"].endswith("15:00:00+09:00") and sent["summary"] == "팀플 회의"


def test_agent_has_no_calendar_tool():
    from tools import TOOLS
    assert not any("calendar" in t["name"] for t in TOOLS)
