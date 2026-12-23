import io

import pytest
from PIL import Image
from streamlit.testing.v1 import AppTest

import llm
from llm import LLMError
from tools import SeenClass, SeenTimetable, parse_by_rules


def run_demo(condition=""):
    app = AppTest.from_file("../app.py", default_timeout=30).run()
    if condition:
        app.text_input[0].set_value(condition).run()
    app.button[0].click().run()
    assert not app.exception
    return app


def test_demo_gives_message_with_one_click():
    app = run_demo()
    assert not any("실패" in m.value for m in app.markdown)
    state = app.session_state.state
    assert state.top and "✅ 전원" in state.message


def test_condition_change_recomputes_without_reading_images():
    app = run_demo()
    before = app.session_state.state
    app.text_input[0].set_value("수요일만 2시간 이상").run()
    assert not app.exception
    after = app.session_state.state
    assert after is before and {t["day"] for t in after.top} == {"수"} and not app.session_state.usage.calls


def test_rename_updates_message():
    app = run_demo("금요일만 오전만")
    assert "팀원" in app.session_state.state.message
    out = app.session_state.state.top[0]["missing"][0]
    box = next(t for t in app.text_input if t.label == "이름" and t.value == out)
    box.set_value("민수").run()
    assert not app.exception and "민수 불가" in app.session_state.state.message


def test_unknown_condition_warns():
    app = run_demo()
    app.text_input[0].set_value("화요일만 화요일 빼고").run()
    assert not app.exception


# --- 대화로 조율하기 ---
def press(app, label):
    next(b for b in app.button if b.label == label).click().run()
    assert not app.exception


def top(app):
    return [f"{t['day']} {t['start']}~{t['end']}" for t in app.session_state.state.top]


@pytest.fixture
def keyless(monkeypatch):
    import dotenv
    monkeypatch.setattr(dotenv, "load_dotenv", lambda *a, **k: False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)


EXAMPLE = "팀원3은 금요일 수업 빠져도 된대. 그리고 저녁은 다들 싫대"


def test_saved_talk_works_without_any_key(keyless):
    app = run_demo()
    before = top(app)
    assert not app.chat_input
    press(app, EXAMPLE)
    assert top(app)[0] == "수 14:30~16:30" and [m["role"] for m in app.session_state.talk] == ["user", "assistant"]
    assert "빠지는 것으로 봤어요" in app.session_state.state.message and not app.session_state.usage.calls
    press(app, "월요일 3시는 왜 안 돼?")  # 예시는 늘 처음 추천에서 시작한다
    assert top(app) == before and len(app.session_state.talk) == 2
    press(app, EXAMPLE)
    press(app, "처음 추천으로 되돌리기")
    assert top(app) == before and not app.session_state.talk and "※" not in app.session_state.state.message


def test_talk_and_screen_conditions_live_together(keyless):
    app = run_demo()
    press(app, EXAMPLE)
    app.text_input[0].set_value("2시간 이상").run()  # 다른 항목만 바꾸면 대화로 바꾼 저녁 제한은 남는다
    limits = app.session_state.state.constraints
    assert (limits.min_minutes, limits.latest_end) == (120, "18:00")
    app.sidebar.slider[0].set_value((9, 22)).run()  # 같은 항목을 화면에서 바꾸면 화면을 따른다
    assert app.session_state.state.constraints.latest_end == "22:00" and app.session_state.state.tuning.skipped


def test_live_talk_and_failure(keyless, monkeypatch):
    from google.genai import types
    monkeypatch.setenv("GEMINI_API_KEY", "test")
    plan = [[("change_condition", {"latest_end": "18:00"}), ("find_times", {})], [("reply", {"text": "바꿨어요."})]]

    def chat(self, system, contents, tools):
        if not plan:
            raise LLMError("한도에 걸렸습니다")
        return types.Content(role="model", parts=[types.Part(function_call=types.FunctionCall(name=n, args=a)) for n, a in plan.pop(0)])
    monkeypatch.setattr(llm.LLM, "chat", chat)
    app = run_demo()
    app.chat_input[0].set_value("저녁은 싫대").run()
    assert not app.exception and top(app)[0] == "수 14:30~16:30" and app.session_state.talk[-1]["text"] == "바꿨어요."
    app.chat_input[0].set_value("또 바꿔 줘").run()
    assert not app.exception and any("바뀌지 않았어요" in e.value for e in app.error)
    assert top(app)[0] == "수 14:30~16:30" and len(app.session_state.talk) == 2


# --- 업로드 흐름(가짜 LLM) ---
def picture(shade):
    out = io.BytesIO()
    Image.new("RGB", (60, 60), (shade, 0, 0)).save(out, "PNG")
    return (f"{shade}.png", out.getvalue(), "image/png")


@pytest.fixture
def reader(monkeypatch):
    """이미지를 읽은 횟수를 센다. mode["fail"]이면 읽기에 실패하고, 확신은 mode["confidence"]를 쓴다."""
    mode = {"reads": 0, "fail": False, "confidence": 0.9}

    def structured(self, kind, system, text, schema, image=None):
        if kind == "text":
            return parse_by_rules(text)
        mode["reads"] += 1
        if mode["fail"]:
            raise LLMError("끊김")
        return SeenTimetable(is_timetable=True, classes=[
            SeenClass(day="월", start="09:00", end="12:00", title="수업", confidence=mode["confidence"])])

    def chat(self, *args):
        raise LLMError("끊김")
    monkeypatch.setattr(llm.LLM, "structured", structured)
    monkeypatch.setattr(llm.LLM, "chat", chat)
    return mode


def upload(app, *shades):
    app.file_uploader[0].set_value([picture(s) for s in shades]).run()
    assert not app.exception
    return app


def fresh():
    import streamlit as st
    st.cache_resource.clear()
    return AppTest.from_file("../app.py", default_timeout=30).run()


def test_names_stay_unique_after_removing_and_adding(reader):
    app = upload(upload(fresh(), 1, 2), 2, 3, 4)
    assert sorted(app.session_state.state.owners.values()) == ["팀원1", "팀원2", "팀원3"]
    assert reader["reads"] == 4


def test_pasting_one_by_one_keeps_working(reader):
    app = fresh()
    for count in range(1, 9):
        upload(app, *range(count))
    assert reader["reads"] == 8 and app.session_state.state.top[0]["people"] == 8


def test_limit_keeps_previous_result(reader):
    app = upload(fresh(), 1, 2)
    app.session_state.used = [__import__("time").time()] * 20
    upload(app, 1, 2, 3)
    assert app.session_state.state.top[0]["people"] == 2
    assert any("더 읽을 수 없어요" in e.value for e in app.error)
    app.session_state.used = []
    app.run()
    assert app.session_state.state.top[0]["people"] == 3


def test_retry_after_failure(reader):
    reader["fail"] = True
    app = upload(fresh(), 1, 2)
    assert not app.session_state.state.message
    reader["fail"] = False
    next(b for b in app.button if "다시 시도" in b.label).click().run()
    assert not app.exception and app.session_state.state.top[0]["people"] == 2


def test_unsure_cell_answer_no_removes_class(reader):
    reader["confidence"] = 0.5
    app = fresh()
    app.text_input[0].set_value("월요일만").run()
    upload(app, 1)
    next(b for b in app.button if b.label == "아니오").click().run()
    assert not app.exception
    state = app.session_state.state
    assert all(not t.classes for t in state.timetables.values())
    assert state.top[0]["range_start"] == "09:00"


def places(app):
    """화면에 나온 순서대로 (종류, 글자)."""
    return [(e.type, next((v for v in (getattr(e, "value", ""), getattr(e, "label", "")) if isinstance(v, str) and v), "")) for e in app.main]


def test_unsure_cell_is_asked_before_the_recommendation(reader):
    reader["confidence"] = 0.5
    shown = [text for _, text in places(upload(fresh(), 1))]
    ask, cards = (next(i for i, text in enumerate(shown) if word in text) for word in ("잘 안 보이는 칸", "추천 시간 TOP 3"))
    assert ask < cards


@pytest.mark.parametrize("condition, notice", [("적당히 좋은 때", "조건을 이해하지 못해"), ("월요일만 9시부터 9시 반까지", "조건에 맞는 시간이 없어요")])
def test_condition_notice_comes_right_after_the_condition(condition, notice):
    app = run_demo()
    app.text_input[0].set_value(condition).run()
    shown = places(app)
    place = next(i for i, (kind, _) in enumerate(shown) if kind == "text_input")
    assert shown[place + 1][0] == "warning" and notice in shown[place + 1][1]


def test_inputs_fold_only_while_there_is_a_recommendation():
    app = run_demo()
    folded = lambda: next(e for e in app.expander if e.label == "캡처·조건 바꾸기").proto.expanded is False
    assert folded()
    app.text_input[0].set_value("월요일만 9시부터 9시 반까지").run()
    assert not app.session_state.state.top and not folded()
    app.text_input[0].set_value("").run()
    assert app.session_state.state.top and folded()


def test_switching_between_demo_and_upload(reader):
    app = fresh()
    next(b for b in app.button if "샘플" in b.label).click().run()
    upload(app, 1)
    assert not app.session_state.demo and app.session_state.state.top[0]["people"] == 1
    upload(app)
    assert app.session_state.state is None


# --- 무료 등급 ---
def test_privacy_warning_is_right_above_the_uploader(reader):
    app = fresh()
    kinds = [(e.type, getattr(e, "value", "") or getattr(e, "label", "")) for e in app.main]
    place = next(i for i, (kind, _) in enumerate(kinds) if kind == "file_uploader")
    kind, text = kinds[place - 1]
    assert kind == "warning" and all(word in text for word in ("이름·학번", "가상 시간표", "제품 개선", "사람이 볼 수"))


def test_usage_shows_requests_tokens_and_no_made_up_price(reader):
    app = upload(fresh(), 1)
    app.session_state.usage.sent()
    app.session_state.usage.add("gemini-3.8-flash", 1200, 30)
    app.run()
    shown = " ".join(m.value for m in app.sidebar.markdown)
    assert "Gemini 요청: 1회" in shown and "입력 1,200 / 출력 30" in shown and "$" not in shown
    assert "예상 비용: 0원 (무료 등급 기준)" in shown


def test_wait_is_announced_when_images_do_not_fit_in_a_minute(reader):
    notice = "분당 한도에 맞춰 나눠 읽어요"
    few, many = upload(fresh(), 1, 2, 3), upload(fresh(), 1, 2, 3, 4)
    assert not any(notice in m.value for m in few.markdown) and any(notice in m.value for m in many.markdown)


def test_clear_condition_change_after_upload_does_not_call_llm(reader, monkeypatch):
    app, asked = upload(fresh(), 1), []
    used = len(app.session_state.used)
    monkeypatch.setattr(llm.LLM, "structured", lambda self, kind, system, text, *a: asked.append(text) or parse_by_rules(text))
    app.text_input[0].set_value("화요일 빼고 1시간 반 이상").run()
    assert not asked and app.session_state.state.constraints.exclude_days == ["화"]
    assert len(app.session_state.used) == used, "부르지 않은 LLM을 사용량에 더했습니다"
    app.text_input[0].set_value("월욜 말고 화요일 빼고").run()
    assert asked == ["월욜 말고 화요일 빼고"] and not app.exception


def test_retry_after_daily_limit_reads_only_the_rest(monkeypatch):
    """진짜 LLM 코드가 하루 한도에 걸려도 읽은 이미지는 남고, 다시 시도하면 못 읽은 것만 읽는다."""
    from google import genai
    from google.genai import errors, types
    limited, reads = [True], []
    daily = errors.ClientError(429, {"error": {"code": 429, "details": [
        {"violations": [{"quotaId": "GenerateRequestsPerDayPerProjectPerModel-FreeTier"}]}, {"retryDelay": "3s"}]}})

    def generate_content(model, contents, config):
        if config.tools:  # 도구 루프는 바로 끝내고 finish에 맡긴다
            return types.GenerateContentResponse(candidates=[types.Candidate(
                finish_reason="STOP", content=types.Content(role="model", parts=[types.Part(text="완료")]))])
        reads.append(contents[0].inline_data.data)
        if limited[0] and len(reads) > 1:
            raise daily
        answer = SeenTimetable(is_timetable=True, classes=[])
        return types.GenerateContentResponse(candidates=[types.Candidate(
            finish_reason="STOP", content=types.Content(role="model", parts=[types.Part(text=answer.model_dump_json())]))])
    monkeypatch.setenv("GEMINI_API_KEY", "test")
    monkeypatch.setenv("GEMINI_MAX_PARALLEL", "1")
    monkeypatch.setattr(genai, "Client", lambda **_: type("C", (), {"models": type("M", (), {"generate_content": staticmethod(generate_content)})}))
    app = upload(fresh(), 1, 2, 3)
    assert len(reads) == 2 and len(app.session_state.state.people()) == 1
    assert any("오늘 쓸 수 있는 무료 한도" in e.value for e in app.error)
    limited[0], first = False, reads[0]
    reads.clear()
    next(b for b in app.button if "다시 시도" in b.label).click().run()
    assert not app.exception and len(reads) == 2 and first not in reads
    assert len(app.session_state.state.people()) == 3


def test_talk_survives_a_late_capture_but_not_a_new_team(reader, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test")
    app = upload(fresh(), 10, 20)
    state = app.session_state.state
    first_person = next(iter(state.images))
    state.tuning.busy.append((first_person, "화", "09:00", "21:00"))
    state.tuning.limits["latest_end"] = "18:00"
    app.session_state.tuning = state.tuning
    upload(app, 10, 20, 30)
    late = app.session_state.state
    assert len(late.people()) == 3 and late.constraints.latest_end == "18:00" and late.tuning.busy
    assert all(not (t["day"] == "화" and not t["missing"]) for t in late.top)
    upload(app, 40, 50)
    assert not app.session_state.state.tuning and app.session_state.state.constraints.latest_end == "21:00"
