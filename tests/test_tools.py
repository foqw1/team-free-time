import io
from itertools import permutations

import pytest
from PIL import Image

import tools
from llm import LLM, LLMError
from scheduler import ClassItem, Constraints, Timetable
from tools import AgentState, check_timetable, clear_rules, draft_message, parse_by_rules, parse_constraints, prepare_image, run_tool


def table(*classes):
    return Timetable(owner="팀원1", classes=[ClassItem(day=d, start=s, end=e, confidence=c) for d, s, e, c in classes])


@pytest.mark.parametrize("row, reason", [
    (("월", "11:00", "10:00", 1), "시작이 종료보다"),
    (("월", "06:00", "08:00", 1), "벗어남"),
    (("월", "09:00", "09:10", 1), "15분~4시간"),
    (("월", "09:00", "14:00", 1), "15분~4시간"),
    (("월", "9시", "10:00", 1), "형식"),
    (("월", "09:75", "11:00", 1), "형식"),
])
def test_rule_violations(row, reason):
    problems, _ = check_timetable(table(row))
    assert len(problems) == 1 and reason in problems[0]


def test_overlap_and_touching_classes():
    assert "겹침" in check_timetable(table(("월", "09:00", "11:00", 1), ("월", "10:30", "12:00", 1)))[0][0]
    assert check_timetable(table(("월", "09:00", "10:30", 1), ("월", "10:30", "12:00", 1)))[0] == []


def test_low_confidence_cells_are_listed():
    assert check_timetable(table(("월", "09:00", "10:00", 0.69), ("화", "09:00", "10:00", 0.7)))[1] == [0]


@pytest.mark.parametrize("text, expected", [
    ("화요일 빼고 1시간 반 이상, 저녁 6시 전", {"exclude_days": ["화"], "min_minutes": 90, "latest_end": "18:00"}),
    ("화요일 빼고", {"exclude_days": ["화"]}),
    ("저녁만", {"earliest_start": "18:00", "latest_end": "22:00"}),
    ("2시간 이상", {"min_minutes": 120}),
    ("월수금만 오후 2시 이후", {"include_days": ["월", "수", "금"], "earliest_start": "14:00"}),
    ("1시간 30분 이상", {"min_minutes": 90}),
    ("일정 잡아 주세요", {}),
    ("월요일만 빼고", {"exclude_days": ["월"]}),
    ("화요일만 안 돼요", {"exclude_days": ["화"]}),
    ("화요일에는 안 돼요", {"exclude_days": ["화"]}),
    ("화요일 불가", {"exclude_days": ["화"]}),
    ("화랑 목 빼고", {"exclude_days": ["화", "목"]}),
    ("화 목 빼고", {"exclude_days": ["화", "목"]}),
    ("월요일이랑 수요일만", {"include_days": ["월", "수"]}),
    ("토요일 포함", {"include_days": ["월", "화", "수", "목", "금", "토"]}),
    ("주말 빼고", {"exclude_days": ["토", "일"]}),
    ("평일 저녁만", {"include_days": ["월", "화", "수", "목", "금"], "earliest_start": "18:00", "latest_end": "22:00"}),
    ("1.5시간 이상", {"min_minutes": 90}),
    ("오후 3시 30분 이후", {"earliest_start": "15:30"}),
    ("밤 12시 전", {"latest_end": "24:00"}),
])
def test_rule_parser(text, expected):
    got = {k: v for k, v in parse_by_rules(text).model_dump().items() if v is not None}
    assert got == expected


def test_empty_condition_uses_defaults_without_calling_llm():
    assert parse_constraints("  ", Constraints(), llm=None) == Constraints()


def test_llm_failure_falls_back_to_rules():
    class Broken:
        def structured(self, *a, **k):
            raise LLMError("실패")
    assert parse_constraints("화요일 빼고", Constraints(), Broken()).exclude_days == ["화"]


def test_impossible_llm_values_fall_back_to_rules():
    class Wrong:
        def structured(self, *a, **k):
            return tools.ConstraintRequest(include_days=None, exclude_days=None, min_minutes=99999, earliest_start=None, latest_end=None)
    assert parse_constraints("2시간 이상", Constraints(), Wrong()).min_minutes == 120


@pytest.mark.parametrize("name, args", [
    ("delete_all", {}), ("extract_timetable", {}), ("extract_timetable", {"image_id": "none"}),
    ("rank_slots", {"x": 1}), ("find_common_slots", {}), ("draft_message", {}), ("rank_slots", None),
])
def test_bad_calls_return_errors_instead_of_raising(name, args):
    text, is_error = run_tool(AgentState(llm=None, images={"a": b""}), name, args)
    assert is_error and text


def test_message_format():
    base = {"start": "15:00", "end": "16:30"}
    text = draft_message([{**base, "day": "수", "missing": []}, {**base, "day": "월", "missing": ["팀원3"]}])
    assert text.splitlines()[1:3] == ["1) 수 15:00~16:30 ✅ 전원", "2) 월 15:00~16:30 ⚠️ 팀원3 불가"]


def test_prepare_image_shrinks_and_rejects():
    out = io.BytesIO()
    Image.new("RGB", (4000, 1000)).save(out, "JPEG")
    assert max(Image.open(io.BytesIO(prepare_image(out.getvalue()))).size) == tools.MAX_SIDE
    with pytest.raises(ValueError, match="열 수 없어요"):
        prepare_image(b"not an image")
    with pytest.raises(ValueError, match="5MB"):
        prepare_image(b"0" * (5 * 1024 * 1024 + 1))


@pytest.mark.parametrize("text", ["아무 말", "화요일만 화요일 빼고 5000분"])
def test_unreadable_condition_raises(text):
    with pytest.raises(ValueError, match="이해하지"):
        parse_constraints(text, Constraints())


def test_condition_is_interpreted_by_llm_only_once():
    calls = []

    class Once:
        def structured(self, *a, **k):
            calls.append(1)
            return parse_by_rules("화요일 빼고")
    cache = {}
    parse_constraints("화욜 노노", Constraints(), Once(), cache)
    again = parse_constraints("화욜 노노", Constraints(min_minutes=90), Once(), cache)
    assert len(calls) == 1 and again.exclude_days == ["화"] and again.min_minutes == 90


def test_long_class_stays_busy():
    state = AgentState(llm=None, timetables={"a": table(("월", "13:00", "18:00", 1), ("화", "12:00", "09:00", 1))})
    assert [c.day for c in state.people()[0].classes] == ["월"]


def test_transparent_png_becomes_white():
    out = io.BytesIO()
    Image.new("RGBA", (50, 50), (0, 0, 0, 0)).save(out, "PNG")
    assert Image.open(io.BytesIO(prepare_image(out.getvalue()))).getpixel((5, 5)) == (255, 255, 255)


@pytest.mark.parametrize("text", [
    "화요일 빼고", "화요일 빼고 1시간 반 이상", "월수금만 오후 2시 이후", "평일 저녁만", "주말 빼고, 2시간 이상",
    "오후 1시부터 오후 6시까지", "13시 30분 이후", "90분 이상", "평일저녁만",
])
def test_clear_condition_never_reaches_llm(text):
    class Never:
        def structured(self, *a, **k):
            raise AssertionError("LLM을 불렀습니다")
    assert parse_constraints(text, Constraints(), Never()) == parse_constraints(text, Constraints())


@pytest.mark.parametrize("text", [
    "", "화욜 노노", "6시 전", "9시 이후", "2시부터 6시까지", "오후 2시부터 6시까지", "2시간 이내", "2시간", "평일 빼고",
    "화요일 말고 수요일", "화요일만 화요일 빼고", "오후만 빼고", "저녁만 오후 7시 이후", "오전 12시 이후", "화요일 빼고 민수 되는 시간",
    "2시간 이상은 싫어요", "화요일 빼고요", "수업 없는 날만", "25시 이전", "화요일은 가능하면 빼고",
])
def test_unclear_condition_is_left_to_llm(text):
    assert clear_rules(text) is None


def test_clear_phrases_mean_the_same_in_any_order():
    parts = {"화요일 빼고": {"exclude_days": ["화"]}, "1시간 30분 이상": {"min_minutes": 90},
             "오후 1시 30분 이후": {"earliest_start": "13:30"}, "오후 6시 반까지": {"latest_end": "18:30"}}
    for size in range(1, 5):
        for order in permutations(parts, size):
            want = {k: v for part in order for k, v in parts[part].items()}
            got = clear_rules(" ".join(order))
            assert got and {k: v for k, v in got.model_dump().items() if v is not None} == want, order


def test_problem_image_must_be_read_again_before_computing():
    bad = table(("월", "12:00", "09:00", 1))
    state = AgentState(llm=None, images={"a": b""}, constraints=Constraints(), timetables={"a": bad}, reads={"a": 1})
    run_tool(state, "validate_timetable", {"image_id": "a"})
    assert run_tool(state, "find_common_slots", {}) == ("문제가 나온 이미지를 extract_timetable로 다시 읽으세요: a", True)
    state.reads["a"] = 2  # 다시 읽어도 그대로면 그 칸만 빼고 계산한다
    assert not run_tool(state, "find_common_slots", {})[1]
