"""이 PC에 로그인된 Claude Code를 LLM 대신 쓰는 로컬 전용 창구.

개인 구독 로그인으로 다른 사람의 요청을 처리하는 것은 허용되지 않는다
(https://code.claude.com/docs/en/legal-and-compliance). 그래서 .env에서 켜고, 이 PC에서 접속했을 때만 쓴다.
"""

from __future__ import annotations

import base64
import json
import os
import shutil
import subprocess
import tempfile
import threading

from google.genai import types
from pydantic import BaseModel, ValidationError

from llm import LLM, LLMError

SECONDS = 60
SLOTS = threading.Semaphore(6)  # 동시에 띄우는 Claude Code 수
LOCAL = {"localhost", "127.0.0.1", "[::1]"}


def relay_ready() -> bool:
    return os.getenv("CLAUDE_RELAY") == "1" and shutil.which("claude") is not None


def is_local(host: str | None, ip: str | None) -> bool:
    """이 PC의 브라우저로 연 화면인지. Streamlit은 localhost 접속의 ip를 None으로 준다."""
    return (host or "").rsplit(":", 1)[0] in LOCAL and ip in (None, "127.0.0.1", "::1")


def relay_model() -> str:
    return os.getenv("CLAUDE_RELAY_MODEL") or "claude-sonnet-5-6"


def _environment() -> dict[str, str]:
    """로그인 위치만 남기고 API 키와 바깥 세션의 설정은 넘기지 않는다."""
    hidden = ("CLAUDE", "ANTHROPIC", "GEMINI", "GOOGLE", "OPENROUTER")
    return {k: v for k, v in os.environ.items() if k == "CLAUDE_CONFIG_DIR" or not k.upper().startswith(hidden)}


class ClaudeRelay(LLM):
    """LLM과 같은 두 함수를 Claude Code로 처리한다. 도구를 모두 끄고 불러서 파일이나 명령에는 손댈 수 없다."""

    def structured(self, kind: str, system: str, text: str, schema: type[BaseModel], image: bytes | None = None):
        data = self._ask(system, text, schema.model_json_schema(), self.effort if kind == "vision" else "low", image)
        try:
            return schema.model_validate(data)
        except ValidationError as error:
            raise LLMError("응답 형식이 맞지 않습니다") from error

    def chat(self, system: str, contents: list[types.Content], tools: list[dict]) -> types.Content:
        """다음에 부를 도구를 JSON으로 받아 Gemini와 같은 모양으로 돌려준다. 도구는 앱이 실행한다."""
        guide = "\n".join(f"- {t['name']}: {t['description']} 인자: {json.dumps(t['input_schema']['properties'], ensure_ascii=False)}"
                          for t in tools)
        history = []
        for part in (p for c in contents for p in c.parts or []):
            if part.text:
                history.append(part.text)
            elif part.function_call:
                history.append(f"[부른 도구] {part.function_call.name} {json.dumps(part.function_call.args or {}, ensure_ascii=False)}")
            elif part.function_response:
                history.append(f"[도구 결과] {part.function_response.name} {json.dumps(part.function_response.response, ensure_ascii=False)}")
        # 도구마다 스키마를 나누지 않고 인자를 한데 모은다. 이름이 같은 인자는 뜻도 같아야 한다
        arguments = {name: spec for t in tools for name, spec in t["input_schema"]["properties"].items()}
        schema = {"type": "object", "additionalProperties": False, "required": ["calls"], "properties": {"calls": {
            "type": "array", "description": "이번 응답에서 부를 도구를 실행할 순서대로. 할 일이 없으면 빈 목록", "items": {
                "type": "object", "additionalProperties": False, "required": ["name"], "properties": {
                    "name": {"type": "string", "enum": [t["name"] for t in tools]},
                    **arguments}}}}}
        data = self._ask(f"{system}\n\n앱이 실행하는 도구\n{guide}\n\n다음에 부를 도구를 calls에 적는다. 인자는 그 도구에 있는 것만 적는다.", "\n".join(history), schema, "low")
        try:
            calls = [types.FunctionCall(id=f"call_{n}", name=c["name"], args={k: v for k, v in c.items() if k != "name" and v is not None})
                     for n, c in enumerate(data["calls"])]
        except (KeyError, TypeError) as error:
            raise LLMError("도구 호출 응답을 받지 못했습니다") from error
        return types.Content(role="model", parts=[types.Part(function_call=c) for c in calls])

    def _ask(self, system: str, text: str, schema: dict, effort: str, image: bytes | None = None):
        if self.down:
            raise LLMError(self.down)
        content = [{"type": "text", "text": text}]
        if image:  # 이미지는 표준 입력으로만 넘긴다. 디스크에 쓰지 않는다
            content.insert(0, {"type": "image", "source": {
                "type": "base64", "media_type": "image/jpeg", "data": base64.b64encode(image).decode()}})
        command = [shutil.which("claude") or "claude", "-p", "--input-format", "stream-json", "--output-format", "stream-json", "--verbose",
                   "--model", relay_model(), "--effort", effort, "--system-prompt", system, "--json-schema", json.dumps(schema),
                   "--tools", "", "--strict-mcp-config", "--setting-sources", "", "--disable-slash-commands", "--no-session-persistence"]
        self.usage.sent()
        try:
            with SLOTS:
                done = subprocess.run(command, input=json.dumps({"type": "user", "message": {"role": "user", "content": content}}) + "\n",
                                      capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=SECONDS,
                                      cwd=tempfile.gettempdir(), env=_environment())
        except subprocess.TimeoutExpired as error:
            raise LLMError("응답 시간이 초과됐습니다") from error
        except OSError as error:
            raise LLMError("Claude Code를 실행하지 못했습니다") from error
        result = self._result(done.stdout)
        if result.get("is_error") or result.get("structured_output") is None:
            said = f"{result.get('result', '')} {done.stderr}".lower()
            if "login" in said or "logged in" in said or "authenticat" in said:
                self.down = "Claude Code 로그인이 필요합니다. 터미널에서 claude를 열고 /login을 실행하세요"
            elif "limit" in said:
                self.down = "Claude Code 사용 한도에 걸렸습니다. 잠시 뒤에 다시 시도해 주세요"
            raise LLMError(self.down or "Claude Code가 답하지 못했습니다")
        used = result.get("usage") or {}
        self.usage.add(relay_model(), sum(used.get(k) or 0 for k in ("input_tokens", "cache_read_input_tokens", "cache_creation_input_tokens")),
                       used.get("output_tokens") or 0)
        return result["structured_output"]

    @staticmethod
    def _result(output: str) -> dict:
        for line in reversed(output.splitlines()):
            try:
                event = json.loads(line)
            except ValueError:
                continue
            if isinstance(event, dict) and event.get("type") == "result":
                return event
        return {}
