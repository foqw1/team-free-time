"""Gemini 호출, 서버 전체의 속도 제한, 요청·토큰 기록. 무료 등급 키를 전제로 한다."""

from __future__ import annotations

import os
import re
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field

import httpx2
from google import genai
from google.genai import errors, types
from pydantic import BaseModel, ValidationError

TIMEOUT = 45.0
MAX_TOKENS = {"vision": 8000, "text": 2000, "chat": 4000}
# 무료 등급 한도는 공식 문서에 숫자가 없어 추정한 값이다. AI Studio에서 확인한 값을 환경 변수로 넣는다.
MAX_PER_MINUTE = 5  # GEMINI_MAX_PER_MINUTE
MAX_PARALLEL = 4  # GEMINI_MAX_PARALLEL
WINDOW = 61.0  # 분당 한도를 세는 구간(초). 1초는 여유
PATIENCE = 130.0  # 한 번의 실행이 속도 제한 때문에 기다리는 시간의 합계 상한(초)
RETRY_WAIT = 60.0  # Gemini가 이보다 오래 기다리라고 하면 기다리지 않고 바로 알린다

OTHER_KEY = "무료 등급을 쓸 수 있는 다른 프로젝트의 키가 필요합니다"
MINUTE_LIMIT = "분당 사용 한도에 걸렸습니다. 1분쯤 뒤에 다시 시도해 주세요"
DAY_LIMIT = "오늘 쓸 수 있는 무료 한도를 다 썼습니다. 한도는 한국 시간 오후 4~5시에 다시 채워집니다"
SOME_LIMIT = "사용 한도에 걸렸습니다. 1분쯤 뒤에도 같으면 하루 한도를 다 쓴 것일 수 있습니다"


def model_name() -> str:
    return os.getenv("GEMINI_MODEL") or "gemini-3.8-flash"


def _limit(name: str, default: int) -> int:
    """환경 변수의 1 이상 정수. 없거나 잘못 적었으면 기본값."""
    text = os.getenv(name, "").strip()
    return int(text) if re.fullmatch(r"0*[1-9]\d{0,5}", text) else default


class LLMError(Exception):
    """사용자에게 보여 줄 수 있는 문장만 담는다."""


class Pace:
    """서버 전체의 동시 호출 수와 분당 요청 수를 지킨다. 모든 사용자가 키 하나의 한도를 나눠 쓴다."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._sent: list[float] = []  # 최근 요청 시각
        self._hold = 0.0  # 이때까지는 아무도 보내지 않는다
        self._waiting = self._running = 0

    def _delay(self, ahead: int) -> float:
        """앞에 ahead개가 있을 때 그다음 요청을 보내기까지 남은 초."""
        now, limit = time.monotonic(), _limit("GEMINI_MAX_PER_MINUTE", MAX_PER_MINUTE)
        self._sent = [t for t in self._sent if t > now - WINDOW]
        plan = list(self._sent)
        for _ in range(ahead + 1):
            plan.append(max(now, self._hold, plan[-limit] + WINDOW if len(plan) >= limit else now))
        return plan[-1] - now

    def expected_wait(self, count: int) -> float:
        """지금 요청 count개를 보내기 시작하면 한도 때문에 기다릴 초."""
        with self._lock:
            return self._delay(self._waiting + count - 1)

    def enter(self, patience: float, stopped: Callable[[], str] = str) -> None:
        """차례가 올 때까지 기다린다. patience초 안에 오지 않거나 stopped()가 이유를 돌려주면 LLMError."""
        deadline = time.monotonic() + patience
        with self._lock:
            if self._delay(self._waiting) > patience:  # 기다려도 안 될 것은 바로 알린다
                raise LLMError(MINUTE_LIMIT)
            self._waiting += 1
        try:
            while True:
                if reason := stopped():
                    raise LLMError(reason)
                with self._lock:
                    delay = self._delay(0)
                    if delay <= 0 and self._running < _limit("GEMINI_MAX_PARALLEL", MAX_PARALLEL):
                        self._sent.append(time.monotonic())
                        self._running += 1
                        return
                if time.monotonic() >= deadline:
                    raise LLMError(MINUTE_LIMIT)
                time.sleep(min(max(delay, 0.05), 1))
        finally:
            with self._lock:
                self._waiting -= 1

    def leave(self) -> None:
        with self._lock:
            self._running -= 1

    def hold(self, seconds: float) -> None:
        with self._lock:
            self._hold = max(self._hold, time.monotonic() + seconds)


PACE = Pace()  # Streamlit은 이 모듈을 한 번만 불러오므로 모든 세션이 함께 쓴다


@dataclass
class Usage:
    calls: list[dict] = field(default_factory=list)  # 답을 받은 호출
    requests: int = 0  # 실패와 재시도까지 포함해 보낸 요청
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def sent(self) -> None:
        with self._lock:
            self.requests += 1

    def add(self, model: str, input_tokens: int, output_tokens: int) -> None:
        with self._lock:
            self.calls.append({"model": model, "input": input_tokens, "output": output_tokens})

    @property
    def input_tokens(self) -> int:
        return sum(c["input"] for c in self.calls)

    @property
    def output_tokens(self) -> int:
        return sum(c["output"] for c in self.calls)


def _quota(error: errors.APIError) -> tuple[bool, float | None]:
    """429 응답에서 (하루 한도인지, 기다리라고 한 초)를 읽는다. 초가 없으면 None."""
    body = error.details if isinstance(error.details, dict) else {}
    body = body.get("error") if isinstance(body.get("error"), dict) else body
    items = [d for d in body.get("details") or [] if isinstance(d, dict)]
    # 하루 한도에도 짧은 retryDelay가 함께 올 수 있어 quotaId를 따로 본다
    daily = any("PerDay" in str(v) for d in items for v in d.get("violations") or [])
    delays = [re.fullmatch(r"(\d+(?:\.\d+)?)s", str(d.get("retryDelay"))) for d in items]
    return daily, next((float(m[1]) for m in delays if m), None)


class LLM:
    """한 번의 실행이 쓰는 호출 창구. 실행마다 새로 만든다."""

    def __init__(self, usage: Usage | None = None, effort: str = "low", patience: float = PATIENCE):
        self.usage = usage or Usage()
        self.effort = effort  # 이미지 인식의 생각 수준(low, medium, high)
        self.patience = patience
        self.down = ""  # 인증 실패나 한도처럼 이 실행에서 다시 불러도 소용없는 이유
        self._lock = threading.Lock()
        self._waiters, self._since, self._waited = 0, 0.0, 0.0

    @property
    def waited(self) -> float:
        """속도 제한 때문에 기다린 초. 여러 호출이 동시에 기다린 시간은 한 번만 센다."""
        with self._lock:
            return self._waited + (time.monotonic() - self._since if self._waiters else 0)

    def structured(self, kind: str, system: str, text: str, schema: type[BaseModel], image: bytes | None = None):
        """스키마에 맞는 객체를 돌려준다. 실패하면 LLMError."""
        parts = [types.Part.from_bytes(data=image, mime_type="image/jpeg")] if image else []
        reply = self._call(kind, [*parts, text], self.effort if kind == "vision" else "low",
                           system_instruction=system, response_mime_type="application/json",
                           response_json_schema=schema.model_json_schema())
        try:
            return schema.model_validate_json(reply.text or "")
        except ValidationError as error:
            raise LLMError("응답 형식이 맞지 않습니다") from error

    def chat(self, system: str, contents: list[types.Content], tools: list[dict]) -> types.Content:
        """에이전트 루프용 호출. 실패하면 LLMError이고, 나머지는 agent.finish가 맡는다.

        돌려준 Content에는 thought_signature가 들어 있으므로 고치지 말고 그대로 contents에 이어 붙인다.
        """
        declarations = [types.FunctionDeclaration(
            name=t["name"], description=t["description"],
            parameters_json_schema=t["input_schema"] if t["input_schema"]["properties"] else None) for t in tools]
        reply = self._call(
            "chat", contents, "low", system_instruction=system,
            tools=[types.Tool(function_declarations=declarations)],
            tool_config=types.ToolConfig(function_calling_config=types.FunctionCallingConfig(mode="VALIDATED")),
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True))  # 도구는 앱이 실행한다
        candidate = reply.candidates[0] if reply.candidates else None
        if not candidate or candidate.finish_reason != types.FinishReason.STOP or not candidate.content:
            raise LLMError("도구 호출 응답을 받지 못했습니다")
        return candidate.content

    def _wait_turn(self) -> None:
        left = self.patience - self.waited
        with self._lock:
            if not self._waiters:
                self._since = time.monotonic()
            self._waiters += 1
        try:
            PACE.enter(left, lambda: self.down)
        finally:
            with self._lock:
                self._waiters -= 1
                if not self._waiters:
                    self._waited += time.monotonic() - self._since

    def _call(self, kind: str, contents: list, thinking: str, **config) -> types.GenerateContentResponse:
        if not self.down and not os.getenv("GEMINI_API_KEY"):
            self.down = "API 키가 없습니다"
        if self.down:
            raise LLMError(self.down)
        model = model_name()
        config = types.GenerateContentConfig(
            max_output_tokens=MAX_TOKENS[kind], thinking_config=types.ThinkingConfig(thinking_level=thinking), **config)
        for retried in (False, True):
            self._wait_turn()
            self.usage.sent()
            try:  # SDK의 재시도는 켜지 않는다. 보낸 요청을 모두 세야 한도를 지킬 수 있다
                client = genai.Client(api_key=os.environ["GEMINI_API_KEY"],
                                      http_options=types.HttpOptions(timeout=int(TIMEOUT * 1000)))
                reply = client.models.generate_content(model=model, contents=contents, config=config)
                break
            except (errors.APIError, httpx2.HTTPError) as error:
                message, wait = self._diagnose(error)
                if retried or wait is None or wait > self.patience - self.waited:
                    if getattr(error, "code", None) == 429:
                        self.down = message  # 남은 이미지로 한도를 더 두드리지 않는다
                    raise LLMError(message) from error
                PACE.hold(wait)
            finally:
                PACE.leave()
        used = reply.usage_metadata
        if used:
            self.usage.add(model, used.prompt_token_count or 0,
                           (used.candidates_token_count or 0) + (used.thoughts_token_count or 0))
        return reply

    def _diagnose(self, error: Exception) -> tuple[str, float | None]:
        """(보여 줄 문장, 다시 부르기 전에 기다릴 초). 다시 부르지 않을 오류면 초는 None."""
        if isinstance(error, httpx2.TimeoutException):
            return "응답 시간이 초과됐습니다", None
        if isinstance(error, httpx2.HTTPError):
            return "서버에 연결하지 못했습니다", 1
        code, text = error.code, str(error.details)
        if code == 429 and not re.search(r"limit: 0\b", text):
            daily, delay = _quota(error)
            if daily:
                return DAY_LIMIT, None
            if delay is None:
                return SOME_LIMIT, None
            return MINUTE_LIMIT, delay + 1 if delay <= RETRY_WAIT else None
        if code in (408, 500, 502, 503, 504):
            return f"요청이 실패했습니다(HTTP {code})", 1
        if "API_KEY_INVALID" in text or code == 401:  # 잘못된 키는 400으로 온다
            self.down = "인증에 실패했습니다"
        elif code in (402, 429) or "free tier is not available" in text.lower():  # 429는 이 모델의 무료 한도가 0일 때
            self.down = f"이 키의 프로젝트에서는 무료 등급을 쓸 수 없습니다. {OTHER_KEY}"
        elif code == 403:
            self.down = "이 API 키로는 쓸 수 없습니다. 키 권한을 확인하세요"
        return self.down or f"요청이 실패했습니다(HTTP {code})", None
