"""Google 캘린더 등록. 사용자가 화면에서 승인 버튼을 눌렀을 때만 app.py가 부른다.

에이전트 도구 목록(tools.TOOLS)에는 일부러 넣지 않았다. LLM이 스스로 일정을 만들 수 없다.
"""

from __future__ import annotations

from datetime import datetime, time, timedelta
from zoneinfo import ZoneInfo

import httpx

from scheduler import DAYS, to_min

SEOUL = ZoneInfo("Asia/Seoul")
URL = "https://www.googleapis.com/calendar/v3/calendars/primary/events"


def next_times(slot: dict, now: datetime | None = None) -> tuple[datetime, datetime]:
    """추천 요일·시각이 다음에 돌아오는 날짜. 오늘이라도 이미 시작했으면 다음 주."""
    now = (now or datetime.now(SEOUL)).astimezone(SEOUL)
    date = now.date() + timedelta(days=(DAYS.index(slot["day"]) - now.weekday()) % 7)

    def at(text: str) -> datetime:
        return datetime.combine(date, time(), SEOUL) + timedelta(minutes=to_min(text))  # 24:00도 다룬다

    start, end = at(slot["start"]), at(slot["end"])
    return (start, end) if start > now else (start + timedelta(days=7), end + timedelta(days=7))


def _reasons(reply: httpx.Response) -> set[str]:
    try:
        return {e.get("reason") for e in reply.json()["error"]["errors"]}
    except (ValueError, KeyError, TypeError, AttributeError):
        return set()


def create_calendar_event(token: str, slot: dict, title: str = "팀플 회의") -> str:
    """일정을 만들고 링크를 돌려준다. 실패하면 사용자용 문장을 담은 ValueError."""
    start, end = next_times(slot)
    body = {"summary": title[:100], "start": {"dateTime": start.isoformat(), "timeZone": "Asia/Seoul"},
            "end": {"dateTime": end.isoformat(), "timeZone": "Asia/Seoul"}}
    try:
        reply = httpx.post(URL, json=body, headers={"Authorization": f"Bearer {token}"}, timeout=10)
    except httpx.HTTPError as error:
        raise ValueError("Google 캘린더에 연결하지 못했어요.") from error
    if reply.status_code == 401:
        raise ValueError("Google 로그인이 만료됐어요. 로그아웃한 뒤 다시 로그인해 주세요.")
    if reply.status_code == 403:
        if _reasons(reply) & {"rateLimitExceeded", "userRateLimitExceeded", "quotaExceeded"}:
            raise ValueError("Google 캘린더 사용 한도를 넘었어요. 잠시 뒤 다시 시도해 주세요.")
        raise ValueError("캘린더 권한이 없어요. 로그아웃한 뒤 다시 로그인해 일정 권한을 허용해 주세요. "
                         "계속되면 앱 관리자가 Google Calendar API를 켰는지 확인해야 해요.")
    if reply.is_error:
        raise ValueError(f"일정을 만들지 못했어요(HTTP {reply.status_code}).")
    return reply.json().get("htmlLink", "")
