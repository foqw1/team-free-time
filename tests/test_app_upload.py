"""업로드 흐름 테스트: 추가·삭제, 데모 전환, 다시 시도, 확신이 낮은 칸.

가짜로 바꾸는 것은 앱이 가져다 쓰는 llm.LLM 하나뿐이다. 에이전트 마무리, 빈 시간 계산, 화면은 모두 실제
코드가 돈다.

AppTest의 한계와 우회
- set_value()는 부를 때마다 모든 파일에 새 file_id를 준다. 실제 브라우저는 남은 파일의 file_id를 지킨다.
  그래서 Page.sync()가 비공개 필드 `_files`를 직접 채운다. Streamlit을 올리면 이 부분이 깨질 수 있다.
- 끌어다 놓기, Ctrl+V(paste_images), 복사 버튼(copy_message)은 자바스크립트라 실행되지 않는다.
  문구는 화면이 아니라 state.message로 확인한다.
- 브라우저가 하는 형식·크기 제한은 거치지 않는다. 앱의 prepare_image가 하는 검사만 확인한다.
- 가짜 chat은 늘 실패하므로 도구 순서는 agent.finish가 정한다. 도구 루프는 test_agent.py가 맡는다.
"""

import io
import os
import socket
import threading
from uuid import uuid4

import dotenv
import pytest
import streamlit as st
from PIL import Image
from streamlit.testing.v1 import AppTest

import agent
import llm
from llm import LLMError, Usage
from tools import READ_FAILED, SeenClass, SeenTimetable, parse_by_rules, prepare_image

RETRY = "못 읽은 이미지 다시 시도"
DEMO = "샘플 시간표로 체험하기"
SECRET_PREFIXES = ("GEMINI_", "GOOGLE_")


# --- 준비 ------------------------------------------------------------------
@pytest.fixture
def outside(monkeypatch):
    """인증 정보를 비우고 소켓을 막는다. 나가려고 한 주소를 돌려준다."""
    for name in list(os.environ):
        if name.upper().startswith(SECRET_PREFIXES) or name.upper().endswith("_PROXY"):
            monkeypatch.delenv(name)
    monkeypatch.setattr(dotenv, "load_dotenv", lambda *a, **k: False)  # .env가 있는 폴더에서 돌려도 읽지 않는다
    attempts = []

    def refuse(host):
        attempts.append(str(host))
        raise OSError("테스트에서는 외부로 연결하지 않습니다")
    monkeypatch.setattr(socket, "getaddrinfo", lambda host, *a, **k: refuse(host))
    # Windows의 asyncio는 자기 자신과 연결하는 socketpair로 시작하므로 그 안의 connect만 통과시킨다.
    real_connect, real_pair, inside = socket.socket.connect, socket.socketpair, threading.local()

    def pair(*args, **kwargs):
        inside.pair = True
        try:
            return real_pair(*args, **kwargs)
        finally:
            inside.pair = False

    def connect(self, address):
        return real_connect(self, address) if getattr(inside, "pair", False) else refuse(address)
    monkeypatch.setattr(socket, "socketpair", pair)
    monkeypatch.setattr(socket.socket, "connect", connect)
    monkeypatch.setattr(socket.socket, "connect_ex", lambda self, address: refuse(address))
    return attempts


class FakeLLM:
    """이미지마다 차례로 돌려줄 인식 결과를 들고, 실제로 읽은 이미지를 기록한다."""

    def __init__(self):
        self.answers, self.names, self.reads, self.calls = {}, {}, [], 0
        self.usage, self.waited = Usage(), 0

    def create(self, usage=None, *_, **__):
        """앱이 LLM(...)을 부르는 자리. 데모는 LLM을 만들지 않는다."""
        self.usage = usage or Usage()
        return self

    def will_read(self, file, *answers):
        key = prepare_image(file[1])
        self.answers[key], self.names[key] = list(answers), file[0]

    def structured(self, kind, system, text, schema, image=None):
        self.calls += 1
        self.usage.add("gemini-3.8-flash", 1000, 100)
        if kind == "text":
            return parse_by_rules(text)
        self.reads.append(self.names[image])
        answer = self.answers[image].pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    def chat(self, *_, **__):
        self.calls += 1
        raise LLMError("도구 루프는 쓰지 않습니다")


@pytest.fixture
def fake(monkeypatch, outside):
    double = FakeLLM()
    double.real = llm.LLM
    monkeypatch.setattr(llm, "LLM", double.create)  # app.py는 실행할 때마다 여기서 다시 가져온다
    monkeypatch.setattr(agent, "LLM", double.create)
    st.cache_resource.clear()  # 서버 전체 사용량이 다른 테스트에서 넘어오지 않게 한다
    yield double
    assert outside == [], "가짜 LLM을 쓰는 테스트가 외부로 연결하려 했습니다"


class Page:
    """브라우저 한 탭. 남아 있는 파일의 file_id를 지키면서 추가하고 지운다."""

    def __init__(self):
        self.app = AppTest.from_file("../app.py", default_timeout=30)
        self.app.secrets = {"for_test": "x"}  # secrets.toml을 대신해 실제 키와 로그인 설정을 읽지 않게 한다
        self.files = []
        self.check(self.app.run())

    def check(self, app):
        assert not app.exception, [e.value for e in app.exception]
        return self

    def sync(self):
        widget = self.app.file_uploader[0]
        widget.set_value([f[1:] for f in self.files] or None)
        if self.files:
            widget._files = list(self.files)
        return self.check(self.app.run())

    def add(self, *files):
        self.files += [(str(uuid4()), name, raw, "image/png") for name, raw in files]
        return self.sync()

    def remove(self, *files):
        names = [name for name, _ in files]
        self.files = [f for f in self.files if f[1] not in names]
        return self.sync()

    def condition(self, text):
        next(t for t in self.app.text_input if t.label.startswith("조건")).set_value(text)
        return self.check(self.app.run())

    def buttons(self, label):
        return [b for b in self.app.button if b.label == label]

    def click(self, label, number=0):
        self.buttons(label)[number].click()
        return self.check(self.app.run())

    @property
    def state(self):
        return self.app.session_state.state

    @property
    def text(self):
        """화면에 보이는 글자. 추천 카드의 시간은 html 요소에 있다."""
        app = self.app
        groups = (app.markdown, app.caption, app.text, app.info, app.warning, app.error, app.subheader, app.get("html"))
        return "\n".join(str(e.value) for group in groups for e in group)

    def names(self):
        return [t.value for t in self.app.text_input if t.label == "이름"]

    def free(self, day, start):
        """그 30분 칸에 가능한 인원."""
        slots = self.state.slots
        hour, minute = map(int, start.split(":"))
        return int(slots[(slots["day"] == day) & (slots["start"] == hour * 60 + minute)]["available"].iloc[0])

    def has_no_result(self):
        return self.state is None and "추천 시간 TOP 3" not in self.text and not self.names()


def capture(name, color):
    out = io.BytesIO()
    Image.new("RGB", (40, 40), color).save(out, "PNG")
    return name, out.getvalue()


def seen(*rows, is_timetable=True):
    """rows: (요일, 시작, 종료[, 확신도])"""
    return SeenTimetable(is_timetable=is_timetable, classes=[
        SeenClass(day=r[0], start=r[1], end=r[2], title="수업", confidence=r[3] if len(r) > 3 else 0.95) for r in rows])


A, B, C, D = (capture(f"{n}.png", c) for n, c in [("a", "red"), ("b", "green"), ("c", "blue"), ("d", "white")])
BROKEN = ("broken.png", b"not an image")


# --- 외부 호출 차단 ---------------------------------------------------------
def test_guard_blocks_the_real_llm(outside, monkeypatch):
    """진짜 LLM 클래스에 가짜 키를 줘도 연결 직전에 막힌다. 예외 종류는 여기서 따지지 않는다."""
    monkeypatch.setenv("GEMINI_API_KEY", "not-a-real-key")
    with pytest.raises(Exception):
        llm.LLM().structured("vision", "s", "t", SeenTimetable, A[1])
    assert outside and all("googleapis.com" in host for host in outside)


@pytest.mark.parametrize("address", [("example.invalid", 443), ("127.0.0.1", 8517)])
def test_guard_blocks_any_address(outside, address):
    with pytest.raises(OSError, match="외부로 연결하지 않습니다"):
        socket.create_connection(address, timeout=1)
    assert outside


def test_without_credentials_nothing_is_sent(outside):
    with pytest.raises(LLMError, match="API 키가 없습니다"):
        llm.LLM().structured("vision", "s", "t", SeenTimetable, A[1])
    assert outside == []


# --- 업로드 추가와 삭제 ------------------------------------------------------
def test_adding_a_file_reads_only_the_new_one(fake):
    fake.will_read(A, seen(("월", "09:00", "12:00")))
    fake.will_read(B, seen(("화", "13:00", "15:00")))
    page = Page().add(A)
    assert fake.reads == ["a.png"] and page.names() == ["팀원1"]
    assert (page.free("월", "09:00"), page.free("화", "13:00")) == (0, 1)

    page.add(B)
    assert fake.reads == ["a.png", "b.png"] and page.names() == ["팀원1", "팀원2"]
    assert (page.free("월", "09:00"), page.free("화", "13:00"), page.free("수", "09:00")) == (1, 1, 2)
    assert "(2/2명)" in page.text and "✅ 전원" in page.state.message


def test_several_files_at_once_are_all_used(fake):
    for file, day in ((A, "월"), (B, "화"), (C, "수")):
        fake.will_read(file, seen((day, "09:00", "12:00")))
    page = Page().add(A, B, C)
    assert sorted(fake.reads) == ["a.png", "b.png", "c.png"]
    assert [page.free(day, "09:00") for day in "월화수목"] == [2, 2, 2, 3]


def test_unrelated_rerun_does_not_run_agent_again(fake):
    fake.will_read(A, seen(("월", "09:00", "12:00")))
    page = Page().add(A)
    before, calls = page.state, fake.calls
    page.check(page.app.run())
    assert page.state is before and fake.calls == calls and fake.reads == ["a.png"]


def test_removing_a_file_removes_its_classes(fake):
    fake.will_read(A, seen(("월", "09:00", "12:00")))
    fake.will_read(B, seen(("화", "13:00", "15:00")))
    page = Page().add(A, B)
    assert page.free("화", "13:00") == 1

    page.remove(B)
    assert len(page.state.images) == 1 and page.names() == ["팀원1"]
    assert (page.free("월", "09:00"), page.free("화", "13:00")) == (0, 1)
    assert "(1/1명)" in page.text and "/2명)" not in page.text
    assert sorted(fake.reads) == ["a.png", "b.png"], "남은 이미지를 다시 읽었습니다"


def test_removing_every_file_clears_the_result(fake):
    fake.will_read(A, seen(("월", "09:00", "12:00")))
    page = Page().add(A)
    assert "추천 시간 TOP 3" in page.text and not page.buttons(DEMO)

    page.remove(A)
    assert page.has_no_result() and page.buttons(DEMO)


def test_removed_file_can_come_back_without_reading_again(fake):
    fake.will_read(A, seen(("월", "09:00", "12:00")))
    page = Page().add(A).remove(A).add(A)
    assert fake.reads == ["a.png"] and page.free("월", "09:00") == 0


def test_default_names_match_the_screen_after_removing_the_first_file(fake):
    """이름 칸에 보이는 이름과 추천·문구에 쓰는 이름은 같아야 하고, 서로 겹치면 안 된다."""
    for file, day in ((A, "월"), (B, "화"), (C, "수"), (D, "목")):
        fake.will_read(file, seen((day, "09:00", "12:00")))
    page = Page().add(A, B, C).remove(A).add(D)
    assert [t.owner for t in page.state.people()] == page.names()
    assert len(set(page.names())) == 3, f"서로 다른 세 사람의 이름이 겹칩니다: {page.names()}"


def test_renamed_person_keeps_the_name_after_another_file_is_removed(fake):
    fake.will_read(A, seen(("월", "09:00", "12:00")))
    fake.will_read(B, seen(("화", "09:00", "12:00")))
    page = Page().add(A, B)
    next(t for t in page.app.text_input if t.label == "이름" and t.value == "팀원2").set_value("민수")
    page.check(page.app.run()).remove(A)
    assert page.names() == ["민수"] and [t.owner for t in page.state.people()] == ["민수"]


def test_duplicate_and_broken_files_are_skipped_with_a_reason(fake):
    fake.will_read(A, seen(("월", "09:00", "12:00")))
    copy = ("copy.png", A[1])
    page = Page().add(A, copy, BROKEN)
    assert len(page.state.images) == 1 and fake.reads == ["a.png"]
    assert "copy.png: 같은 이미지가 두 번" in page.text and "broken.png: 이미지 파일을 열 수 없어요" in page.text

    page.remove(copy, BROKEN)
    assert "copy.png" not in page.text and "broken.png" not in page.text and page.state.top


def test_too_many_files_show_no_result_until_some_are_removed(fake):
    many = [capture(f"{n}.png", (n * 20, 0, 0)) for n in range(9)]
    for file in many:
        fake.will_read(file, seen(("월", "09:00", "12:00")))
    page = Page().add(*many[:2]).add(*many[2:])
    assert page.has_no_result() and "지금 9장이에요" in page.text and len(fake.reads) == 2

    page.remove(many[8])
    assert len(page.state.people()) == 8 and "지금 9장이에요" not in page.text


# --- 데모와 업로드 전환 -------------------------------------------------------
def test_demo_to_upload_leaves_nothing_from_demo(fake):
    page = Page().click(DEMO)
    assert len(page.state.people()) == 4 and "데모: 가상 팀원 4명" in page.text
    assert fake.calls == 0 and not page.app.session_state.usage.calls

    fake.will_read(A, seen(("월", "09:00", "12:00")))
    page.add(A)
    assert len(page.state.images) == 1 and all(key.startswith("img_") for key in page.state.timetables)
    assert page.names() == ["팀원1"] and "(1/1명)" in page.text and "/4명)" not in page.text
    assert "데모:" not in page.text and "저장된 인식 결과" not in page.text
    assert not page.app.session_state.demo and page.app.session_state.usage.calls


def test_upload_to_demo_leaves_nothing_from_upload(fake):
    fake.will_read(A, seen(("월", "09:00", "12:00", 0.4)))
    page = Page().add(A, BROKEN)
    assert "잘 안 보이는 칸이 1개" in page.text and "broken.png" in page.text

    page.remove(A, BROKEN)
    assert page.has_no_result()
    page.click(DEMO)
    assert sorted(page.state.timetables) == ["demo1", "demo2", "demo3", "demo4"]
    assert len(page.names()) == 4 and "/1명)" not in page.text and "데모: 가상 팀원 4명" in page.text
    assert "잘 안 보이는 칸" not in page.text and "broken.png" not in page.text and "처리: 저장된 인식 결과" in page.text
    assert not page.app.session_state.usage.calls and fake.reads == ["a.png"]


def test_demo_result_disappears_even_if_the_upload_cannot_be_opened(fake):
    page = Page().click(DEMO).add(BROKEN)
    assert page.has_no_result() and "데모:" not in page.text and "broken.png" in page.text
    page.remove(BROKEN)
    assert page.has_no_result() and page.buttons(DEMO)


def test_demo_result_disappears_if_reading_the_upload_fails(fake):
    fake.will_read(A, LLMError("끊김"))
    page = Page().click(DEMO).add(A)
    assert READ_FAILED in page.text and "추천 시간 TOP 3" not in page.text and "데모:" not in page.text
    assert not page.state.top and page.state.message == ""


def test_upload_demo_upload_restores_the_upload_result(fake):
    fake.will_read(A, seen(("월", "09:00", "12:00")))
    page = Page().add(A)
    message = page.state.message
    page.remove(A).click(DEMO)
    assert page.state.message != message
    page.add(A)
    assert page.state.message == message and fake.reads == ["a.png"] and "데모:" not in page.text


# --- 인식 실패와 다시 시도 -----------------------------------------------------
def test_retry_reads_only_the_failed_image_and_adds_it(fake):
    fake.will_read(A, seen(("월", "09:00", "12:00")))
    fake.will_read(B, LLMError("응답 시간이 초과됐습니다"), seen(("화", "13:00", "15:00")))
    page = Page().add(A, B)
    assert "팀원2 이미지는 계산에서 빠졌어요" in page.text
    assert f"{READ_FAILED}. 응답 시간이 초과됐습니다" in page.text
    assert len(page.state.people()) == 1 and page.free("화", "13:00") == 1

    fake.reads.clear()
    page.click(RETRY)
    assert fake.reads == ["b.png"]
    assert len(page.state.people()) == 2 and page.free("화", "13:00") == 1 and page.free("수", "13:00") == 2
    assert not page.buttons(RETRY) and READ_FAILED not in page.text and "(2/2명)" in page.text


def test_retry_button_stays_until_reading_succeeds(fake):
    fake.will_read(A, LLMError("끊김"), LLMError("끊김"), seen(("월", "09:00", "12:00")))
    page = Page().add(A)
    assert page.buttons(RETRY) and not page.state.message
    page.click(RETRY)
    assert page.buttons(RETRY) and not page.state.message and len(fake.reads) == 2
    page.click(RETRY)
    assert not page.buttons(RETRY) and page.state.message and len(fake.reads) == 3
    page.check(page.app.run())
    assert len(fake.reads) == 3, "성공한 뒤의 재실행에서 또 읽었습니다"


def test_retry_is_offered_when_gemini_cannot_connect(fake, outside, monkeypatch):
    """진짜 LLM 코드가 Gemini 연결 오류를 만나도 앱이 멈추지 않고 다시 시도를 보여 준다."""
    fake.will_read(A, seen(("월", "09:00", "12:00")))
    page = Page()
    with monkeypatch.context() as real:
        real.setenv("GEMINI_API_KEY", "not-a-real-key")
        real.setattr(llm, "LLM", fake.real)
        try:
            page.add(A)
        finally:
            assert outside and all("googleapis.com" in host for host in outside)
            outside.clear()  # 일부러 부른 것이라 fake의 마지막 검사에서 뺀다
    assert READ_FAILED in page.text and "서버에 연결하지 못했습니다" in page.text
    page.click(RETRY)
    assert page.state.message and not page.buttons(RETRY)


def test_image_that_is_not_a_timetable_has_no_retry(fake):
    fake.will_read(A, seen(is_timetable=False))
    page = Page().add(A)
    assert "시간표가 아닌 것 같아요" in page.text and not page.buttons(RETRY)


def test_retry_keeps_answers_given_for_other_images(fake):
    fake.will_read(A, seen(("월", "13:00", "17:00", 0.4)))
    fake.will_read(B, LLMError("끊김"), seen(("화", "09:00", "12:00")))
    page = Page().add(A, B).click("아니오")
    page.click(RETRY)
    assert page.free("월", "13:00") == 2 and "잘 안 보이는 칸" not in page.text


# --- 확신이 낮은 칸 ----------------------------------------------------------
@pytest.fixture
def unsure(fake):
    """월요일 13~17시가 흐린 한 명. 수업이면 17시, 아니면 13시가 첫 추천이다."""
    fake.will_read(A, seen(("월", "09:00", "12:00"), ("월", "13:00", "17:00", 0.4)))
    page = Page().condition("월요일만").add(A)
    assert "팀원1 · 월 13:00~17:00 수업" in page.text and "이 칸이 수업 맞나요?" in page.text
    assert page.free("월", "13:00") == 0 and "1) 월 17:00~19:00" in page.state.message
    return page


def test_yes_keeps_the_class(unsure):
    before = unsure.state.message
    unsure.click("예")
    assert unsure.free("월", "13:00") == 0 and unsure.state.message == before
    assert len(unsure.state.people()[0].classes) == 2
    assert not unsure.buttons("예") and "잘 안 보이는 칸" not in unsure.text


def test_no_frees_the_time_in_result_and_message(unsure):
    unsure.click("아니오")
    assert unsure.free("월", "13:00") == 1 and unsure.free("월", "09:00") == 0
    assert "1) 월 13:00~15:00" in unsure.state.message and "13:00~15:00" in unsure.text
    assert not unsure.buttons("아니오") and "잘 안 보이는 칸" not in unsure.text
    assert list(unsure.app.data_editor[0].value["시작"]) == ["09:00"], "아래 표에는 지운 칸이 남아 있습니다"


def test_answer_survives_adding_another_file(unsure, fake):
    fake.will_read(B, seen(("월", "09:00", "10:00")))
    unsure.click("아니오").add(B)
    assert unsure.free("월", "13:00") == 2 and "잘 안 보이는 칸" not in unsure.text


def test_each_answer_changes_only_its_own_cell(fake):
    fake.will_read(A, seen(("월", "09:00", "11:00", 0.4), ("화", "09:00", "11:00", 0.5), ("수", "09:00", "11:00", 0.7)))
    page = Page().add(A)
    assert "잘 안 보이는 칸이 2개" in page.text and len(page.buttons("아니오")) == 2

    page.click("아니오", 1)
    assert [page.free(day, "09:00") for day in "월화수"] == [0, 1, 0]
    assert "잘 안 보이는 칸이 1개" in page.text
    page.click("예")
    assert [page.free(day, "09:00") for day in "월화수"] == [0, 1, 0] and not page.buttons("예")


def test_unsure_cell_is_asked_even_when_it_blocks_every_candidate(fake):
    """흐린 칸 때문에 후보가 없을 때야말로 물어봐야 한다. README: 0.7보다 낮은 칸은 화면에서 묻는다."""
    fake.will_read(A, seen(("월", "09:00", "13:00"), ("월", "13:00", "17:00"), ("월", "17:00", "21:00", 0.4)))
    page = Page().condition("월요일만").add(A)
    assert not page.state.top and "조건에 맞는 시간이 없어요" in page.text
    assert page.buttons("아니오"), "후보가 없으면 확신이 낮은 칸을 묻지 않습니다"
    page.click("아니오")
    assert "1) 월 17:00~19:00" in page.state.message
