import json
import subprocess
from types import SimpleNamespace

import pytest
from google.genai import types

import relay
from llm import LLMError
from relay import ClaudeRelay, is_local, relay_ready
from tools import TOOLS, SeenTimetable

SEEN = {"is_timetable": True, "classes": [{"day": "월", "start": "09:00", "end": "10:00", "title": "수업", "confidence": 0.9}]}


@pytest.fixture
def claude(monkeypatch):
    """claude 명령을 대신한다. answer에 넣은 결과를 돌려주고 받은 인자를 기록한다."""
    box = SimpleNamespace(answer={"structured_output": SEEN}, calls=[], error=None)

    def run(command, **options):
        box.calls.append((command, options))
        if box.error:
            raise box.error
        event = {"type": "result", "usage": {"input_tokens": 10, "cache_read_input_tokens": 5, "output_tokens": 3}, **box.answer}
        return SimpleNamespace(stdout='{"type":"system"}\n' + json.dumps(event), stderr="", returncode=0)
    monkeypatch.setattr(relay.subprocess, "run", run)
    return box


@pytest.mark.parametrize("host, ip, expected", [
    ("localhost:8501", None, True), ("127.0.0.1:8501", "127.0.0.1", True), ("[::1]:8501", "::1", True),
    ("192.168.0.5:8501", "192.168.0.9", False), ("localhost:8501", "192.168.0.9", False),
    ("team-free-time.streamlit.app", None, False), ("localhost.evil.com", None, False), (None, None, False), ("", None, False)])
def test_only_this_pc_may_use_the_login(host, ip, expected):
    assert is_local(host, ip) is expected


def test_relay_is_off_by_default(monkeypatch):
    monkeypatch.setattr(relay.shutil, "which", lambda _: "claude")
    assert not relay_ready()
    monkeypatch.setenv("CLAUDE_RELAY", "1")
    assert relay_ready()
    monkeypatch.setattr(relay.shutil, "which", lambda _: None)
    assert not relay_ready()


def test_image_goes_through_stdin_without_tools_or_saved_session(claude, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "secret")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "secret")
    llm = ClaudeRelay()
    assert llm.structured("vision", "시스템", "읽어 줘", SeenTimetable, b"jpeg") == SeenTimetable(**SEEN)
    command, options = claude.calls[0]
    assert command[command.index("--tools") + 1] == "" and "--no-session-persistence" in command
    sent = json.loads(options["input"])["message"]["content"]
    assert [c["type"] for c in sent] == ["image", "text"] and "읽어 줘" not in " ".join(command)
    assert "secret" not in options["env"].values()
    assert (llm.usage.requests, llm.usage.input_tokens, llm.usage.output_tokens) == (1, 15, 3)


def test_chat_returns_tool_calls_and_passes_results_back(claude):
    claude.answer = {"structured_output": {"calls": [{"name": "extract_timetable", "image_id": "a"}, {"name": "rank_slots"}]}}
    llm, contents = ClaudeRelay(), [types.Content(role="user", parts=[types.Part(text="이미지 ID: a")])]
    reply = llm.chat("시스템", contents, TOOLS)
    assert [(p.function_call.name, p.function_call.args) for p in reply.parts] == [("extract_timetable", {"image_id": "a"}), ("rank_slots", {})]
    contents += [reply, types.Content(role="user", parts=[types.Part(function_response=types.FunctionResponse(
        name="extract_timetable", response={"output": "수업 3개"}))])]
    llm.chat("시스템", contents, TOOLS)
    assert "수업 3개" in json.loads(claude.calls[1][1]["input"])["message"]["content"][0]["text"]


@pytest.mark.parametrize("answer, message", [
    ({"is_error": True, "result": "Not logged in · Please run /login"}, "로그인이 필요"),
    ({"is_error": True, "result": "You've hit your session limit"}, "사용 한도")])
def test_hopeless_failure_is_not_repeated(claude, answer, message):
    claude.answer, llm = answer, ClaudeRelay()
    for _ in range(2):
        with pytest.raises(LLMError, match=message):
            llm.structured("vision", "s", "t", SeenTimetable, b"x")
    assert len(claude.calls) == 1


@pytest.mark.parametrize("error", [subprocess.TimeoutExpired("claude", 60), FileNotFoundError()])
def test_process_failure_becomes_llm_error(claude, error):
    claude.error = error
    with pytest.raises(LLMError):
        ClaudeRelay().structured("vision", "s", "t", SeenTimetable, b"x")


def test_wrong_shape_is_rejected(claude):
    claude.answer = {"structured_output": {"classes": "없음"}}
    with pytest.raises(LLMError, match="형식"):
        ClaudeRelay().structured("vision", "s", "t", SeenTimetable, b"x")
