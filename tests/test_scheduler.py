import pytest
from pydantic import ValidationError

from scheduler import ClassItem, Constraints, Timetable, find_common_slots, rank_slots, to_min

NAMES = ["팀원1", "팀원2", "팀원3"]


def table(owner, *classes):
    return Timetable(owner=owner, classes=[ClassItem(day=d, start=s, end=e) for d, s, e in classes])


THREE = [
    table("팀원1", ("월", "09:00", "12:00"), ("수", "13:00", "15:00")),
    table("팀원2", ("월", "13:00", "18:00"), ("수", "09:00", "10:15")),
    table("팀원3", ("월", "12:00", "13:00"), ("수", "16:30", "18:00")),
]


def cell(slots, day, start):
    return slots[(slots.day == day) & (slots.start == to_min(start))].iloc[0]


def test_three_timetables_by_hand():
    limits = Constraints(include_days=["월", "수"], latest_end="18:00")
    slots = find_common_slots(THREE, limits)
    everyone = {(r.day, r.start) for r in slots.itertuples() if r.available == 3}
    expected = {("수", m) for a, b in [("10:30", "13:00"), ("15:00", "16:30")] for m in range(to_min(a), to_min(b), 30)}
    assert everyone == expected


def test_class_ending_mid_cell_blocks_that_cell():
    slots = find_common_slots(THREE, Constraints())
    assert cell(slots, "수", "10:00").unavailable == [1]
    assert cell(slots, "수", "10:30").unavailable == []


def test_class_starting_mid_cell_blocks_that_cell():
    slots = find_common_slots([table("a", ("월", "10:45", "12:00"))], Constraints())
    assert cell(slots, "월", "10:30").available == 0
    assert cell(slots, "월", "10:00").available == 1


def test_ranked_slots_are_free_and_do_not_overlap():
    limits = Constraints(include_days=["수"], latest_end="18:00", min_minutes=90)
    top = rank_slots(find_common_slots(THREE, limits), limits, NAMES[:3])
    everyone = [t for t in top if not t["missing"]]
    assert {(t["start"], t["end"]) for t in everyone} == {("10:30", "12:00"), ("15:00", "16:30")}  # 12:30까지 늘리면 점심 감점
    assert top[0]["missing"] == []


def test_lunch_penalty_prefers_afternoon():
    limits = Constraints(include_days=["월"], earliest_start="12:00", latest_end="15:00")
    top = rank_slots(find_common_slots([table("a"), table("b")], limits), limits, NAMES[:2], top=1)
    assert (top[0]["start"], top[0]["end"]) == ("13:00", "15:00")
    assert (top[0]["range_start"], top[0]["range_end"]) == ("12:00", "15:00")


def test_everyone_impossible_falls_back_to_one_missing():
    people = [table("팀원1", ("월", "09:00", "15:00")), table("팀원2", ("월", "15:00", "21:00")), table("팀원3")]
    limits = Constraints(include_days=["월"])
    top = rank_slots(find_common_slots(people, limits), limits, NAMES[:3])
    assert top and all(len(t["missing"]) == 1 and t["available"] == 2 for t in top)


def test_two_people_never_get_a_one_person_meeting():
    people = [table("a", ("월", "09:00", "15:00")), table("b", ("월", "15:00", "21:00"))]
    limits = Constraints(include_days=["월"])
    assert rank_slots(find_common_slots(people, limits), limits, NAMES[:2]) == []


def test_same_owner_name_is_counted_separately():
    people = [table("민수", ("월", "09:00", "21:00")), table("민수")]
    slots = find_common_slots(people, Constraints(include_days=["월"]))
    assert set(slots.available) == {1}


def test_two_people_with_the_same_name_count_as_two_missing():
    people = [table("민수", ("월", "09:00", "15:00")), table("민수", ("월", "15:00", "21:00")), table("a"), table("b")]
    limits = Constraints(include_days=["월"], min_minutes=180, earliest_start="13:00", latest_end="17:00")
    assert rank_slots(find_common_slots(people, limits), limits, [p.owner for p in people]) == []


def test_excluded_day_and_empty_input():
    limits = Constraints(exclude_days=["화"])
    assert "화" not in set(find_common_slots(THREE, limits).day)
    assert rank_slots(find_common_slots([], limits), limits, NAMES[:0]) == []


def test_no_days_left():
    limits = Constraints(include_days=["화"], exclude_days=["화"])
    assert rank_slots(find_common_slots(THREE, limits), limits, NAMES[:3]) == []


@pytest.mark.parametrize("bad", [{"exclude_days": ["X"]}, {"min_minutes": 0}, {"earliest_start": "18:00", "latest_end": "09:00"}, {"latest_end": "25:00"}])
def test_bad_constraints_are_rejected(bad):
    with pytest.raises(ValidationError):
        Constraints(**bad)
