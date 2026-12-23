"""공통 빈 시간 계산과 순위 규칙. LLM을 쓰지 않는 결정적 계산만 둔다."""

from __future__ import annotations

import re

import pandas as pd
from pydantic import BaseModel, Field, field_validator, model_validator

DAYS = ["월", "화", "수", "목", "금", "토", "일"]
WEEKDAYS = DAYS[:5]
STEP = 30  # 격자 한 칸(분)
MAX_PEOPLE_OUT = 1  # 전원 가능한 시간이 모자랄 때 빠져도 되는 인원

# 점수 규칙
SCORE_EVERYONE = 100
SCORE_PER_STEP = 5
PENALTY_LUNCH = 10  # 12:00~13:00과 겹침
PENALTY_LATE = 10  # 20시 이후와 겹침
PENALTY_EARLY = 5  # 10시 이전 시작
LONG_MEETING = 120  # 추천 길이 상한(최소 길이가 더 길면 그 값)


def to_min(text: str) -> int:
    """'09:30' → 570. 형식이 틀리면 ValueError."""
    if not re.fullmatch(r"\d{1,2}:\d{2}", text or ""):
        raise ValueError(f"시각 형식이 HH:MM이 아닙니다: {text!r}")
    hour, minute = map(int, text.split(":"))
    if minute > 59 or hour > 24 or (hour == 24 and minute):
        raise ValueError(f"존재하지 않는 시각입니다: {text!r}")
    return hour * 60 + minute


def to_text(minutes: int) -> str:
    return f"{minutes // 60:02d}:{minutes % 60:02d}"


class ClassItem(BaseModel):
    day: str
    start: str
    end: str
    title: str = ""
    confidence: float = 1.0


class Timetable(BaseModel):
    owner: str
    classes: list[ClassItem] = Field(default_factory=list)


class Constraints(BaseModel):
    include_days: list[str] = Field(default_factory=lambda: list(WEEKDAYS))
    exclude_days: list[str] = Field(default_factory=list)
    min_minutes: int = Field(default=60, ge=30, le=480)
    earliest_start: str = "09:00"
    latest_end: str = "21:00"

    @field_validator("include_days", "exclude_days")
    @classmethod
    def _known_days(cls, value: list[str]) -> list[str]:
        unknown = [d for d in value if d not in DAYS]
        if unknown:
            raise ValueError(f"알 수 없는 요일: {unknown}")
        return [d for d in DAYS if d in value]

    @model_validator(mode="after")
    def _time_order(self) -> "Constraints":
        if to_min(self.earliest_start) >= to_min(self.latest_end):
            raise ValueError("시작 가능 시각이 종료 시각보다 늦습니다")
        return self

    @property
    def days(self) -> list[str]:
        return [d for d in self.include_days if d not in self.exclude_days]

    def summary(self) -> str:
        length = f"{self.min_minutes // 60}시간" if self.min_minutes >= 60 else ""
        if self.min_minutes % 60:
            length = f"{length} {self.min_minutes % 60}분".strip()
        return f"{'·'.join(self.days) or '요일 없음'} / {length} 이상 / {self.earliest_start}~{self.latest_end}"


def find_common_slots(timetables: list[Timetable], constraints: Constraints) -> pd.DataFrame:
    """30분 칸마다 가능 인원 수와 불가능한 사람을 계산한다.

    수업이 칸의 일부만 차지해도 그 칸은 불가능으로 본다(10:15 종료 → 10:00 칸 불가).
    """
    first = -(-to_min(constraints.earliest_start) // STEP) * STEP
    last = to_min(constraints.latest_end) // STEP * STEP
    grid = pd.DataFrame(
        [(day, start) for day in constraints.days for start in range(first, last, STEP)],
        columns=["day", "start"],
    )
    people = pd.DataFrame(index=grid.index)
    for number, table in enumerate(timetables):
        busy = pd.Series(False, index=grid.index)
        for item in table.classes:
            begin, finish = to_min(item.start), to_min(item.end)
            busy |= (grid["day"] == item.day) & (grid["start"] < finish) & (grid["start"] + STEP > begin)
        people[number] = busy
    grid["available"] = len(timetables) - people.sum(axis=1).astype(int) if timetables else 0
    # 이름은 겹칠 수 있으므로 사람을 timetables의 번호로 적는다.
    grid["unavailable"] = [
        [i for i, is_busy in enumerate(row) if is_busy] for row in people.itertuples(index=False)
    ] if timetables else [[] for _ in range(len(grid))]
    return grid


def _score(start: int, end: int, missing: int) -> int:
    score = (SCORE_EVERYONE if missing == 0 else 0) + (end - start) // STEP * SCORE_PER_STEP
    if start < 13 * 60 and end > 12 * 60:
        score -= PENALTY_LUNCH
    if end > 20 * 60:
        score -= PENALTY_LATE
    if start < 10 * 60:
        score -= PENALTY_EARLY
    return score


def rank_slots(slots: pd.DataFrame, constraints: Constraints, owners: list[str], top: int = 3) -> list[dict]:
    """추천 시간 목록. 전원 가능을 먼저 채우고, 모자라면 1명 빼고 가능한 시간을 더한다."""
    people = len(owners)
    if slots.empty or people == 0:
        return []
    shortest = -(-constraints.min_minutes // STEP) * STEP
    longest = max(shortest, LONG_MEETING)
    # 두 명이 하는 회의에서 한 명이 빠지면 회의가 아니므로 최소 2명은 남아야 한다.
    allowed_out = MAX_PEOPLE_OUT if people - MAX_PEOPLE_OUT >= 2 else 0

    candidates = []
    for day, rows in slots.groupby("day", sort=False):
        cells = dict(zip(rows["start"], rows["unavailable"]))
        for start in cells:
            missing: list[int] = []
            end = start
            while end in cells and end - start < longest:
                missing += [person for person in cells[end] if person not in missing]
                if len(missing) > allowed_out:
                    break
                end += STEP
                if end - start >= shortest:
                    candidates.append(
                        {"day": day, "start": start, "end": end, "missing": list(missing),
                         "score": _score(start, end, len(missing))}
                    )

    picked: list[dict] = []
    while candidates and len(picked) < top:
        used_days = [p["day"] for p in picked]
        best = min(
            candidates,
            key=lambda c: (len(c["missing"]), used_days.count(c["day"]), -c["score"], DAYS.index(c["day"]), c["start"]),
        )
        picked.append(best)
        candidates = [
            c for c in candidates
            if c["day"] != best["day"] or c["end"] <= best["start"] or c["start"] >= best["end"]
        ]
    return [_describe(p, slots, owners) for p in picked]


def _describe(slot: dict, slots: pd.DataFrame, owners: list[str]) -> dict:
    """화면용 정보와, 같은 조건으로 앞뒤로 이어지는 전체 구간을 붙인다."""
    rows = slots[slots["day"] == slot["day"]]
    fits = {s for s, out in zip(rows["start"], rows["unavailable"]) if set(out) <= set(slot["missing"])}
    begin, finish = slot["start"], slot["end"]
    while begin - STEP in fits:
        begin -= STEP
    while finish in fits:
        finish += STEP
    return {
        "day": slot["day"],
        "start": to_text(slot["start"]),
        "end": to_text(slot["end"]),
        "missing": [owners[i] for i in slot["missing"]],
        "available": len(owners) - len(slot["missing"]),
        "people": len(owners),
        "score": slot["score"],
        "range_start": to_text(begin),
        "range_end": to_text(finish),
    }


def recommend(timetables: list[Timetable], constraints: Constraints) -> tuple[pd.DataFrame, list[dict], str]:
    """격자, 추천 목록, 안내 문장을 돌려준다. 후보가 없으면 최소 길이만 줄여 다시 찾는다."""
    slots = find_common_slots(timetables, constraints)
    for length in [constraints.min_minutes, *(m for m in (60, 30) if m < constraints.min_minutes)]:
        limits = constraints.model_copy(update={"min_minutes": length})
        top = rank_slots(slots, limits, [t.owner for t in timetables])
        if top:
            break
    notes = []
    if top and length != constraints.min_minutes:
        notes.append(f"{constraints.min_minutes}분 이상 비는 시간이 없어 최소 길이를 {length}분으로 줄였어요.")
    if top and all(t["missing"] for t in top):
        notes.append("전원이 되는 시간이 없어 1명 빼고 가능한 시간을 골랐어요.")
    return slots, top, " ".join(notes)
