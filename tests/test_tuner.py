import json
from pathlib import Path

import pytest
from google.genai import types

from llm import LLMError
from scheduler import ClassItem, Constraints, Timetable
from tools import AgentState, recalculate
from tuner import TOOLS, Replay, Tuning, run_turn, unknown_times

DATA = Path(__file__).parent.parent / "data"


def call(tool, **args):
    return {"name": tool, "args": args}


FIND = call("find_times")


@pytest.fixture
def state():
    """데모 팀원 4명. 처음 1순위는 월 17:30~19:30."""
    tables = {}
    for n, path in enumerate(sorted((DATA / "demo").glob("*.json")), 1):
        classes = json.loads(path.read_text(encoding="utf-8"))["classes"]
        tables[f"d{n}"] = Timetable(owner=f"팀원{n}", classes=[ClassItem(**c) for c in classes])
    state = AgentState(llm=None, images=dict.fromkeys(tables, b""), owners={k: t.owner for k, t in tables.items()},
                       timetables=tables, constraints=Constraints(), tuning=Tuning())
    recalculate(state)
    return state


def turn(state, *steps, text="부탁", talk=()):
    return run_turn(state, Constraints(), text, Replay(list(steps)), talk)


def slots(state):
    return [f"{t['day']} {t['start']}~{t['end']}" for t in state.top]


def test_request_changes_result_but_not_the_original(state):
    before, message = slots(state), state.message
    done = turn(state, [call("skip_class", person="팀원 3", day="금"), call("change_condition", latest_end="18:00"), FIND],
                [call("reply", text="이제 1순위는 수 14:30~16:30이에요.")])
    assert slots(done.state) == ["수 14:30~16:30", "목 13:00~15:00", "금 12:00~14:00"]
    assert done.reply.startswith("이제") and [icon for icon, _ in done.steps] == ["event_busy", "tune", "calculate"]
    assert "※ 팀원3 금 10:00 수업은 빠지는 것으로 봤어요" in done.state.message
    assert slots(state) == before and state.message == message and not state.tuning


def test_busy_leave_out_and_undo(state):
    busy = turn(state, [call("add_busy", person="팀원2", day="수", start="15:00", end="17:00"), FIND]).state
    assert "수 14:30~16:30" not in slots(busy)
    without = turn(busy, [call("leave_out", person="팀원1"), FIND]).state
    assert {t["people"] for t in without.top} == {3} and "※ 팀원1 빼고 계산했어요" in without.message
    one = turn(without, [call("undo", what="사람", person="팀원2"), FIND]).state
    assert one.tuning == Tuning(out=["d1"])
    assert slots(turn(one, [call("undo", what="전부"), FIND]).state) == slots(state)


def test_busy_for_everyone(state):
    done = turn(state, [call("add_busy", person="모두", day="월", start="12:00", end="21:00"), FIND])
    assert all(t["day"] != "월" for t in done.state.top)


def test_two_people_must_stay(state):
    done = turn(state, [call("leave_out", person=f"팀원{n}") for n in (1, 2, 3)])
    assert len(done.state.people()) == 2


def test_question_changes_nothing(state):
    done = turn(state, [call("who_is_busy", day="월", start="15:00", end="16:00")], [call("reply", text="팀원2가 월 14:30~17:30 수업이에요.")])
    assert done.reply.startswith("팀원2") and not done.changed and slots(done.state) == slots(state)


def test_change_is_always_recalculated(state):
    """find_times를 빠뜨려도 답장이 먼저 나가지 않고, 코드가 다시 계산한다."""
    done = turn(state, [call("change_condition", latest_end="18:00")], [call("reply", text="바꿨어요.")])
    assert slots(done.state)[0] == "수 14:30~16:30" and "수 14:30~16:30" in done.reply


def test_made_up_time_is_never_shown(state):
    done = turn(state, [call("change_condition", latest_end="18:00"), FIND], [call("reply", text="1순위는 목 13:30~15:00이에요.")])
    assert "13:30" not in done.reply and "수 14:30~16:30" in done.reply


@pytest.mark.parametrize("text, wrong", [
    ("목 13:00~15:00이 좋아요", []), ("목요일 13:00~15:00", []), ("금 13:00~15:00", ["금 13:00~15:00"]),
    ("오후 1시에 만나요", []), ("11시에 만나요", ["11시"]), ("2시간 이상으로 찾았어요", [])])
def test_unknown_times(text, wrong):
    assert unknown_times(text, "1순위 목 13:00~15:00 모두 가능") == wrong


@pytest.mark.parametrize("bad", [
    call("delete_everything"), call("skip_class", person="없는 사람", day="월"), call("skip_class", person="팀원1", day="토"),
    call("add_busy", person="팀원1", day="월", start="15:00", end="14:00"), call("add_busy", person="팀원1", day="월", start="3시", end="5시"),
    call("change_condition"), call("change_condition", days=[]), call("change_condition", min_minutes=5),
    call("change_condition", earliest_start="20:00", latest_end="10:00"), call("find_times", extra=1), call("undo", what="사람")])
def test_bad_call_is_reported_and_ignored(state, bad):
    done = turn(state, [bad])
    assert not done.changed and not done.steps and slots(done.state) == slots(state) and done.reply


def test_failure_leaves_result_alone(state):
    class Broken(Replay):
        def chat(self, *args):
            if len(args[1]) > 1:
                raise LLMError("끊김")
            return super().chat(*args)
    before = slots(state)
    with pytest.raises(LLMError):
        run_turn(state, Constraints(), "부탁", Broken([[call("change_condition", latest_end="18:00"), FIND]]))
    assert slots(state) == before and not state.tuning


def test_loop_stops(state):
    class Endless(Replay):
        asked = 0

        def chat(self, *_):
            self.asked += 1
            return types.Content(role="model", parts=[types.Part(function_call=types.FunctionCall(name="find_times", args={}))])
    llm = Endless([])
    assert run_turn(state, Constraints(), "부탁", llm).reply and llm.asked == 6


def test_agent_sees_people_talk_and_request(state):
    class Spy(Replay):
        def chat(self, system, contents, tools):
            self.saw = contents[0].parts[0].text
            return super().chat(system, contents, tools)
    llm = Spy([])
    run_turn(state, Constraints(), "저녁은 싫대", llm, [{"role": "user", "text": "앞서 한 말"}])
    assert "팀원2: 월 14:30~17:30 회계원리" in llm.saw and "앞서 한 말" in llm.saw and llm.saw.endswith("저녁은 싫대")


def test_same_argument_name_means_the_same():
    """relay는 모든 도구의 인자를 한데 모아 보내므로, 이름이 같으면 받는 값도 같아야 한다."""
    kinds = {}
    for tool in TOOLS:
        for name, spec in tool["input_schema"]["properties"].items():
            kind = {t.get("type") for t in spec.get("anyOf", [spec])} - {"null"}
            assert kinds.setdefault(name, kind) == kind


def test_saved_examples_still_work(state):
    """AI 없이 보여 주는 예시가 지금 코드에서도 저장된 답장까지 그대로 나오는지."""
    for text, steps in json.loads((DATA / "demo_chat.json").read_text(encoding="utf-8")).items():
        done = turn(state, *steps, text=text)
        assert done.steps and done.reply == steps[-1][-1]["args"]["text"]
