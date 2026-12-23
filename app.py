"""팀플 빈 시간 찾기: 캡처를 올리면 추천 시간과 단톡 문구까지 한 번에 만든다."""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from contextlib import nullcontext
from dataclasses import replace
from html import escape
from itertools import groupby
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st
from dotenv import load_dotenv
from pydantic import ValidationError
from streamlit.errors import StreamlitSecretNotFoundError

from agent import run_agent
from calendar_api import create_calendar_event, next_times
from components import copy_box, paste_listener
from llm import LLM, LLMError, PACE, Usage
from relay import ClaudeRelay, is_local, relay_ready
from scheduler import DAYS, STEP, WEEKDAYS, ClassItem, Constraints, Timetable, to_min, to_text
from tools import (CONDITION_WARNING, LOW_CONFIDENCE, MAX_IMAGE_MB, MAX_IMAGES, READ_FAILED, AgentState, class_problem, clear_rules,
                   parse_constraints, prepare_image, recalculate)
from tuner import Replay, Tuning, first, limited, run_turn

# 새로 읽는 이미지(조건 해석은 1장으로 침) 수의 상한. 세션 상한은 새로고침으로 풀리므로 서버 상한이 실제 방어선이다.
SESSION_PER_MINUTE = 20
SERVER_PER_MINUTE = 80
SERVER_PER_DAY = 1000
DEMO = Path(__file__).parent / "data" / "demo"
SAVED_TALK = Path(__file__).parent / "data" / "demo_chat.json"  # 실제 대화에서 기록한 도구 호출
IDEAS = ["저녁 시간은 빼 줘", "2시간 이상 되는 시간으로 찾아줘"]

load_dotenv()
st.set_page_config(page_title="팀플 빈 시간 찾기", page_icon=":material/event_available:", layout="centered")


def tone(name: str) -> str:
    """config.toml의 테마 색. 지금 화면이 라이트인지 다크인지는 브라우저가 고른다."""
    return f"light-dark({st.get_option(f'theme.light.{name}')}, {st.get_option(f'theme.dark.{name}')})"


SIZES = st.get_option("theme.headingFontSizes")  # 큰 것부터 6단계. CSS에서는 --t1~--t6

st.markdown(f"""<style>
.stApp {{ {" ".join(f"--t{n}: {size};" for n, size in enumerate(SIZES, 1))} --main: {tone("primaryColor")}; --page: {tone("backgroundColor")}; --soft: {tone("secondaryBackgroundColor")}; --line: {tone("borderColor")};
  --muted: {tone("grayTextColor")}; --tint: {tone("blueBackgroundColor")}; --ink: {tone("blueTextColor")};
  --warn-bg: {tone("orangeBackgroundColor")}; --warn: {tone("orangeTextColor")}; }}
""" + """
.block-container { padding-top: 3rem; max-width: 760px; }
.icon { font-family: "Material Symbols Rounded"; font-weight: 400; font-style: normal; line-height: 1; text-transform: none; white-space: nowrap; }
.hero { word-break: keep-all; }
.hero .name { color: var(--main); font-weight: 700; }
.hero h1 { margin: .35rem 0 1rem; padding: 0; font-size: var(--t1); font-weight: 800; line-height: 1.32; letter-spacing: -.02em; }
.hero h1 em { color: var(--main); font-style: normal; }
.hero.small h1 { margin: 0; color: var(--main); font-size: var(--t4); }
.hero .less { display: flex; flex-wrap: wrap; align-items: baseline; color: var(--muted); }
.hero .less b { color: var(--main); font-size: var(--t3); font-weight: 800; }
.stButton button { min-height: 52px; border: 0; background: var(--soft); transition: background-color .15s ease; }
.stButton button:hover { background: var(--tint); color: var(--ink); }
.stButton button p { font-weight: 700; }
[data-testid="stCaptionContainer"] { opacity: 1; }
[data-testid="stCaptionContainer"] p { color: var(--muted); }
[data-testid="stMultiSelect"] [data-tag], [data-testid="stMultiSelect"] [data-tag] * { color: var(--page) !important; }
[data-testid="stFileUploaderDropzone"] { min-height: 190px; flex-direction: column; justify-content: center; align-items: center;
  gap: .75rem; border: 1.5px dashed var(--main); border-radius: 20px; background: var(--tint); text-align: center; }
[data-testid="stFileUploaderDropzone"] button:not([data-testid="stBaseButton-minimal"]) { min-height: 52px; padding: 0 1.6rem; border: 0; background: var(--main); color: var(--page); }
[data-testid="stFileUploaderDropzone"] button:not([data-testid="stBaseButton-minimal"]):hover { filter: brightness(.93); }
[data-testid="stFileUploaderDropzone"] button p { font-size: 0; }
[data-testid="stFileUploaderDropzone"] button p::after { content: "캡처 고르기"; font-size: var(--t4); font-weight: 700; }
[data-testid="stFileChipDeleteBtn"] button { min-width: 48px; min-height: 48px; color: var(--muted); }
[data-testid="stTextInput"] input, [data-testid="stExpander"] summary { min-height: 48px; }
[data-testid="stChatInputSubmitButton"] { min-width: 48px; min-height: 48px; }
.st-key-privacy p { font-size: var(--t5); word-break: keep-all; }
[data-testid="stFileUploaderDropzoneInstructions"] { display: none; }
.cards, .steps { display: grid; gap: .75rem; list-style: none; margin: 0 !important; padding: 0 !important; word-break: keep-all; }
.cards { grid-template-columns: 1fr 1fr; }
.cards li { margin: 0 !important; padding: 1.25rem 1.35rem; border-radius: 20px; background: var(--soft); }
.cards li:first-child { grid-column: 1 / -1; padding: 1.7rem 1.8rem; background: var(--main); color: var(--page); }
.cards li:nth-child(2):last-child { grid-column: 1 / -1; }
.rank { color: var(--muted); font-size: var(--t5); font-weight: 600; }
.when { margin: .15rem 0 .8rem; font-size: var(--t3); font-weight: 800; line-height: 1.35; letter-spacing: -.01em; }
.cards li:first-child .when { font-size: var(--t1); line-height: 1.25; }
.cards li:first-child :is(.rank, .sub) { color: inherit; }
.chip { display: inline-block; padding: .25rem .7rem; border-radius: 99px; font-size: var(--t5); font-weight: 700; background: var(--tint); color: var(--ink); }
.chip.out { background: var(--warn-bg); color: var(--warn); }
.cards li:first-child .chip:not(.out) { background: var(--page); color: var(--main); }
.sub { margin-top: .6rem; color: var(--muted); font-size: var(--t5); }
.legend { display: flex; flex-wrap: wrap; gap: .3rem 1.1rem; color: var(--muted); font-size: var(--t5); }
.legend i { display: inline-block; width: .95rem; height: .95rem; margin-right: .4rem; border-radius: 4px; vertical-align: -.12rem; }
.did { display: flex; align-items: center; gap: .5rem; padding: .12rem 0; color: var(--muted); font-size: var(--t5); }
.did .icon { flex: none; color: var(--main); font-size: var(--t3); }
.said { margin: .2rem 0 .45rem; white-space: pre-line; word-break: keep-all; overflow-wrap: anywhere; }
.chip { max-width: 100%; }
.tuned { display: flex; flex-wrap: wrap; align-items: center; gap: .4rem; }
.tuned b { margin-right: .3rem; font-size: var(--t5); }
.steps { grid-template-columns: repeat(3, 1fr); padding-top: 1rem !important; text-align: center; }
.steps li { margin: 0 !important; font-weight: 700; }
.steps .icon { display: grid; place-items: center; width: 64px; height: 64px; margin: 0 auto .6rem; border-radius: 99px; background: var(--soft); color: var(--main); font-size: var(--t2); }
.steps small { display: block; color: var(--muted); font-weight: 400; font-size: var(--t5); }
@media (max-width: 640px) {
  .block-container { padding-top: 3.5rem; } .hero:not(.small) h1 { font-size: var(--t2); } .cards li { padding: 1.1rem; }
  .cards li:first-child { padding: 1.4rem; } .cards li:first-child .when { font-size: var(--t2); } }
@media (max-width: 379px) { .cards { grid-template-columns: 1fr; } }
@media (prefers-reduced-motion: reduce) { * { transition: none !important; } }
</style>""", unsafe_allow_html=True)


def secret(name: str):
    try:
        return st.secrets.get(name)
    except StreamlitSecretNotFoundError:
        return None


for variable in ("GEMINI_API_KEY", "GEMINI_MODEL", "GEMINI_MAX_PER_MINUTE", "GEMINI_MAX_PARALLEL"):
    if not os.getenv(variable) and secret(variable):
        os.environ[variable] = str(secret(variable))

if (Path(__file__).parent / ".streamlit" / "secrets.toml").exists():
    try:
        st.secrets.get("auth")
    except StreamlitSecretNotFoundError:
        st.warning("secrets.toml을 읽지 못했어요. 따옴표와 저장 형식(BOM 없는 UTF-8)을 확인해 주세요.")

memory = st.session_state
for key, value in {"state": None, "known": {}, "names": {}, "signature": None, "used": [], "requests": {}, "version": 0,
                   "demo": False, "seconds": 0.0, "usage": Usage(), "skipped": [], "parsed": {},
                   "talk": [], "tuning": Tuning(), "base": Constraints(), "people": (), "log": {}}.items():
    memory.setdefault(key, value)


# 개인 로그인으로 다른 사람의 요청을 처리하지 않도록, 이 PC에서 연 화면에서만 Claude Code를 쓴다
RELAY = relay_ready() and is_local(st.context.headers.get("Host"), st.context.ip_address)
PROVIDER = "Claude Code" if RELAY else "Gemini"
CAN_TALK = RELAY or bool(os.getenv("GEMINI_API_KEY"))


def new_llm(**options) -> LLM:
    return (ClaudeRelay if RELAY else LLM)(memory.usage, **options)


@st.cache_resource
def server_used() -> tuple[list[float], threading.Lock]:
    return [], threading.Lock()


def allowed(count: int) -> bool:
    """이미지 count장을 더 읽어도 되면 사용량에 더하고 True."""
    now = time.time()
    shared, lock = server_used()
    with lock:
        shared[:] = [t for t in shared if now - t < 86400]
        memory.used = [t for t in memory.used if now - t < 60]
        recent = sum(now - t < 60 for t in shared)
        if (len(memory.used) + count > SESSION_PER_MINUTE or recent + count > SERVER_PER_MINUTE
                or len(shared) + count > SERVER_PER_DAY):
            return False
        shared.extend([now] * count)
        memory.used += [now] * count
        return True


def name_people(images: dict[str, bytes]) -> dict[str, str]:
    """이미지마다 이름을 한 번만 정한다. 이미지를 지우고 더해도 남은 사람의 이름은 그대로다."""
    names: dict[str, str] = {}
    for key in images:
        name = memory.names.get(key)
        if not name or name in names.values():
            taken = {memory.names.get(k) for k in images} | set(names.values())
            name = next(f"팀원{n}" for n in range(1, 99) if f"팀원{n}" not in taken)
        names[key] = memory.names[key] = name
    return names


# --- 계산 ------------------------------------------------------------------
def use_base(base: Constraints) -> None:
    """기본 조건을 바꾼다. 대화로 바꾼 조건은 남기되, 방금 화면에서 직접 바꾼 항목은 화면 쪽을 따른다."""
    state, old = memory.state, memory.base
    days = (old.include_days, old.exclude_days) == (base.include_days, base.exclude_days)
    limits = {k: v for k, v in state.tuning.limits.items() if (days if k.endswith("_days") else getattr(old, k) == getattr(base, k))}
    try:
        state.constraints = limited(base, limits)
    except ValueError:
        state.constraints, limits = base, {}
    state.tuning.limits, memory.base = limits, base
    recalculate(state)


def apply_condition(text: str, defaults: Constraints) -> None:
    """조건 문장이나 기본값이 바뀌었을 때만 다시 해석한다."""
    state: AgentState = memory.state
    key = (text, defaults.model_dump_json())
    if key == memory.parsed.get("key"):
        return
    memory.parsed = {"key": key, "warning": ""}
    try:
        new = text.strip() and text.strip() not in memory.requests and not clear_rules(text) and not memory.demo
        llm = new_llm(patience=65) if new and allowed(1) else None
        with st.spinner("조건을 해석하는 중…" + ("" if RELAY else " 무료 등급의 분당 한도에 걸리면 1분쯤 기다려요.")) if llm else nullcontext():
            base = parse_constraints(text, defaults, llm, memory.requests)
    except ValueError:
        base = defaults
        memory.parsed["warning"] = CONDITION_WARNING
    use_base(base)


def start(images: dict[str, bytes], known: dict[str, Timetable], text: str, defaults: Constraints, demo: bool, progress) -> None:
    """캡처를 읽어 결과를 만든다. 진행 상태는 화면 위쪽의 progress에 보여 주고, 끝난 기록은 결과 맨 아래에 남긴다."""
    lines: list[str] = []

    def note(line: str) -> None:
        lines.append(line)
        st.write(line)

    if demo or memory.demo or not set(images) & set(memory.people):  # 같은 팀에 캡처를 더한 것이면 대화로 바꾼 내용을 이어 간다
        memory.talk, memory.tuning = [], Tuning()
    memory.usage, memory.demo, memory.people = Usage(), demo, tuple(images)
    llm = None if demo else new_llm()
    began, running = time.monotonic(), []
    with progress, st.status("에이전트가 일하는 중…", expanded=True) as box:
        if demo:
            note(":material/folder_open: 저장된 인식 결과를 불러왔어요.")
        elif not RELAY and len(images) > len(known) and (wait := PACE.expected_wait(len(images) - len(known) + 2)) > 5:  # 루프 요청 2회
            note(f":material/hourglass_top: 무료 등급의 분당 한도에 맞춰 나눠 읽어요. 읽는 시간 말고도 {wait:.0f}초쯤 더 기다려요.")
        try:
            state = run_agent(images, text, llm=llm, owners=name_people(images), defaults=defaults, known=known,
                              notify=note, requests=memory.requests, on_start=running.append)
        finally:  # 도는 중에 화면을 건드려 처음부터 다시 돌더라도, 이미 읽은 이미지는 또 읽지 않는다
            for key, table in running[0].timetables.items() if running else ():
                if key not in running[0].rejected and key not in running[0].problems:
                    memory.known[key] = table
        memory.seconds = time.monotonic() - began
        done = "완료" if state.message else "추천 시간을 만들지 못했어요"
        memory.log = {"label": f"{done} · {memory.seconds:.1f}초", "state": "complete" if state.message else "error", "lines": lines}
        box.update(label=memory.log["label"], state=memory.log["state"], expanded=False)
    memory.state = state
    state.tuning = memory.tuning = memory.tuning.only(images)
    if state.constraints:
        memory.base = state.constraints
        use_base(state.constraints)
    memory.version += 1
    memory.parsed = {"key": (text, defaults.model_dump_json()), "warning": state.warning}


# --- 사이드바 --------------------------------------------------------------
def sidebar() -> Constraints:
    with st.sidebar:
        st.header("설정")
        days = st.multiselect("기본 요일", DAYS, default=WEEKDAYS)
        length = st.select_slider("최소 회의 길이", [30, 60, 90, 120, 150, 180], value=60, format_func=lambda m: f"{m}분")
        first, last = st.slider("시간 범위", 7, 23, (9, 21), format="%d시")
        login_box()
    try:
        return Constraints(include_days=days or WEEKDAYS, min_minutes=length, earliest_start=f"{first:02d}:00", latest_end=f"{last:02d}:00")
    except ValidationError:
        st.sidebar.warning("시간 범위가 비어 있어 09~21시로 계산해요.")
        return Constraints(include_days=days or WEEKDAYS, min_minutes=length)


def login_box() -> None:
    if not secret("auth"):
        return
    st.divider()
    st.subheader("Google 캘린더")
    if st.user.is_logged_in:
        st.caption("로그인됨. 추천 시간 아래에서 등록할 수 있어요.")
        st.button("로그아웃", on_click=st.logout)
    else:
        st.caption("로그인하면 화면이 새로 열려요. 캡처를 올리기 전에 로그인해 주세요.")
        st.button("Google로 로그인", on_click=st.login)


def usage_box() -> None:
    usage: Usage = memory.usage
    with st.sidebar:
        st.divider()
        st.subheader("이번 실행")
        st.write(f"{PROVIDER} 요청: {usage.requests}회")
        st.write(f"토큰: 입력 {usage.input_tokens:,} / 출력 {usage.output_tokens:,}")
        st.write("예상 비용: " + ("추가 요금 없음 (구독 한도 사용)" if RELAY else "0원 (무료 등급 기준)"))


# --- 결과 ------------------------------------------------------------------
def show_cards(state: AgentState) -> None:
    st.subheader("추천 시간 TOP 3")
    if state.note:
        st.info(state.note)
    cards = []
    for number, slot in enumerate(state.top, 1):
        who = f"{', '.join(slot['missing'])} 불가" if slot["missing"] else "전원 가능"  # 이름은 사용자가 적으므로 escape한다
        moved = (slot["range_start"], slot["range_end"]) != (slot["start"], slot["end"])
        cards.append(f'<li><div class="rank">{number}순위</div><div class="when">{slot["day"]}요일<br>{slot["start"]}~{slot["end"]}</div>'
                     f'<span class="chip{" out" if slot["missing"] else ""}">{escape(who)} ({slot["available"]}/{slot["people"]}명)</span>'
                     + (f'<div class="sub">{slot["range_start"]}~{slot["range_end"]} 안에서 옮겨도 돼요</div>' if moved else "") + "</li>")
    st.html(f'<ol class="cards">{"".join(cards)}</ol>')


def show_calendar(state: AgentState) -> None:
    if not secret("auth") or not st.user.is_logged_in:
        return
    st.markdown("**이 일정으로 등록할까요?**")
    st.caption("버튼을 누르면 내 Google 캘린더에 '팀플 회의'가 바로 만들어져요.")
    for number, (column, slot) in enumerate(zip(st.columns(3), state.top)):
        begin, _ = next_times(slot)
        label = f"{begin.month}/{begin.day}({slot['day']}) {slot['start']}~{slot['end']} 등록"
        done = f"event-{begin.isoformat()}-{slot['end']}"
        if column.button(label, icon=":material/event:", key=f"cal{number}", disabled=done in memory):
            try:
                link = create_calendar_event(st.user.tokens["access"], slot)
            except KeyError:
                st.error("캘린더 권한을 받지 못했어요. 로그아웃한 뒤 다시 로그인해 주세요. "
                         "계속되면 앱 관리자가 expose_tokens 설정을 확인해야 해요.")
            except ValueError as error:
                st.error(str(error))
            else:
                memory[done] = True
                st.success(f"등록했어요. [일정 열기]({link})")


def pixels(step: int) -> int:
    """글자 크기 단계를 px로. Plotly는 rem을 받지 않는다."""
    return round(float(SIZES[step - 1].removesuffix("rem")) * 16)


def show_heatmap(state: AgentState) -> None:
    """모두 되는 시간과 추천이 먼저 보이는 주간 표. 이어진 같은 칸은 한 블록으로 묶어 글자를 하나만 적는다."""
    st.subheader("요일별 가능 인원")
    slots, owners = state.slots, [t.owner for t in state.people()]
    if slots is None or slots.empty:
        return
    people = len(owners)
    mode = st.context.theme.type or "light"
    color = {name: st.get_option(f"theme.{mode}.{name}") for name in (
        "primaryColor", "backgroundColor", "textColor", "orangeBackgroundColor", "orangeTextColor", "chartSequentialColors")}
    pale, best, page = color["chartSequentialColors"][:3], color["chartSequentialColors"][9], color["backgroundColor"]
    shades = [pale[round(2 * n / max(people - 1, 1))] for n in range(people)] + [color["primaryColor"]]

    table = slots.pivot(index="start", columns="day", values="available")
    table = table[[d for d in DAYS if d in table.columns]]
    hover = slots.assign(text=[f"{d} {to_text(m)}~{to_text(m + STEP)}<br>가능 {n}/{people}명<br>불가: {escape(', '.join(owners[i] for i in out)) or '없음'}"
                               for d, m, n, out in zip(slots["day"], slots["start"], slots["available"], slots["unavailable"])])
    figure = px.imshow(table.to_numpy(), x=list(range(len(table.columns))), y=[m + STEP / 2 for m in table.index], aspect="auto",
                       zmin=-.5, zmax=people + .5,
                       color_continuous_scale=[(edge / (people + 1), shade) for n, shade in enumerate(shades) for edge in (n, n + 1)])
    figure.update_traces(xgap=4, hovertemplate="%{customdata}<extra></extra>",
                         customdata=hover.pivot(index="start", columns="day", values="text")[table.columns].to_numpy())

    def block(x: int, begin: int, end: int, text: str, ink: str, fill: str) -> None:
        figure.add_shape(type="rect", x0=x - .5, x1=x + .5, y0=begin, y1=end, fillcolor=fill, line=dict(color=page, width=4))
        for hour in range(begin // 60 * 60 + 60, end, 60):
            figure.add_shape(type="line", x0=x - .5, x1=x + .5, y0=hour, y1=hour, line=dict(color=page, width=1), opacity=.7)
        figure.add_annotation(x=x, y=(begin + end) / 2, text=text, showarrow=False,
                              font=dict(color=ink, size=pixels(5)), bgcolor=fill, borderpad=1)  # 바탕색을 깔아 시간 구분선이 글자를 지나지 않게 한다

    first, last = int(table.index[0]), int(table.index[-1]) + STEP
    for x, day in enumerate(table.columns):
        picked = {}
        for rank, slot in enumerate(state.top, 1):
            if slot["day"] == day:
                picked |= dict.fromkeys(range(to_min(slot["start"]), to_min(slot["end"]), STEP), (rank, bool(slot["missing"])))
        for (count, pick), group in groupby(table.index, key=lambda m: (table.at[m, day], picked.get(m))):
            starts = list(group)
            begin, end = int(starts[0]), int(starts[-1]) + STEP
            if pick:
                fill, ink = (color["orangeBackgroundColor"], color["orangeTextColor"]) if pick[1] else (best, page)
                block(x, begin, end, f"<b>{pick[0]}순위</b>", ink, fill)
            elif count == people:
                block(x, begin, end, "<b>모두 가능</b>" if len(table.columns) <= 5 else "<b>모두</b>", page, shades[count])
            else:
                block(x, begin, end, f"{count}명", color["textColor"], shades[count])
    hours = range(-(-first // 60) * 60, last + 1, 60)
    figure.update_xaxes(side="top", fixedrange=True, title=None, showgrid=False, tickvals=list(range(len(table.columns))),
                        ticktext=[f"<b>{d}</b>" for d in table.columns], tickfont=dict(size=pixels(5)))
    figure.update_yaxes(fixedrange=True, title=None, showgrid=False, range=[last, first], tickvals=list(hours),
                        ticktext=[to_text(m) for m in hours], tickfont=dict(size=pixels(6)))
    figure.update_layout(height=max(320, 24 * len(table) + 60), margin=dict(l=0, r=0, t=34, b=8), coloraxis_showscale=False)
    names = [(best, "추천 시간"), (color["primaryColor"], "모두 가능"), (pale[2], "일부만 가능 (진할수록 많이)")]
    if any(slot["missing"] for slot in state.top):
        names.insert(1, (color["orangeBackgroundColor"], "1명 빼고 추천"))
    st.html('<div class="legend">' + "".join(f'<span><i style="background:{c}"></i>{name}</span>' for c, name in names) + "</div>")
    st.plotly_chart(figure, width="stretch", config={"displayModeBar": False})
    st.caption("칸에 마우스를 올리거나 누르면 안 되는 사람을 볼 수 있어요.")


def step_line(icon: str, text: str) -> str:
    return f'<div class="did"><span class="icon" aria-hidden="true">{icon}</span>{escape(text)}</div>'


def show_talk(state: AgentState) -> None:
    """대화로 조율하기. AI를 쓸 수 없는 곳에서는 샘플에서만 저장된 대화를 보여 준다."""
    if not state.constraints or not (CAN_TALK or memory.demo):
        return
    st.subheader("말로 조율하기", anchor=False)
    if CAN_TALK:
        st.caption(f"사정을 말하면 에이전트가 조건을 바꾸고 다시 찾아요. 대화와 이름·수업 이름은 {'Anthropic(Claude Code)' if RELAY else 'Google Gemini API'}로 전송돼요.")
    else:
        st.caption("눌러 보세요. AI가 고른 순서는 저장된 대화 예시이고, 빈 시간 계산은 지금 실제로 해요.")
    for message in memory.talk:
        with st.chat_message(message["role"], avatar=":material/person:" if message["role"] == "user" else ":material/auto_awesome:"):
            st.html("".join(step_line(*step) for step in message.get("steps", [])) + f'<p class="said">{escape(message["text"])}</p>'
                    + (f'<span class="chip">{escape(message["change"])}</span>' if message.get("change") else ""))
    saved = json.loads(SAVED_TALK.read_text(encoding="utf-8")) if memory.demo else {}
    ideas = list(saved) if memory.demo else IDEAS
    asked = None
    if not memory.talk or not CAN_TALK:
        for number, idea in enumerate(ideas):
            if st.button(idea, key=f"idea{number}", icon=":material/chat_bubble:", width="stretch"):
                asked = idea
    if CAN_TALK:
        with st.container():  # 바깥에 두면 화면 아래에 고정되고, 결과가 나올 때 추천 카드 대신 맨 아래로 내려간다
            asked = st.chat_input("예: 팀원3은 금요일 수업 빠져도 된대", max_chars=300) or asked
    if asked and asked.strip():
        talk_once(state, asked.strip(), None if CAN_TALK else saved[asked])
    if state.tuning:
        st.html('<div class="tuned"><b>대화로 바꾼 것</b>' + "".join(f'<span class="chip">{escape(t)}</span>' for t in state.tuning.summary(state)) + "</div>")
        if st.button("처음 추천으로 되돌리기", icon=":material/undo:"):
            state.tuning = memory.tuning = Tuning()
            memory.talk = []
            use_base(memory.base)
            st.rerun()


def talk_once(state: AgentState, text: str, saved: list | None) -> None:
    """부탁 하나를 처리하고, 끝까지 됐을 때만 결과를 바꾼다."""
    if saved is None and not allowed(1):
        st.error("지금은 더 답할 수 없어요. 1분쯤 뒤에 다시 말해 주세요.")
        return
    talk = memory.talk
    if saved is not None:  # 저장된 예시는 처음 추천에서 시작한 대화다
        talk, state = [], replace(state, tuning=Tuning(), constraints=memory.base)
        recalculate(state)
    before = first(state)
    with st.chat_message("user", avatar=":material/person:"):
        st.html(f'<p class="said">{escape(text)}</p>')
    with st.status("에이전트가 조율하는 중…", expanded=True) as box:
        try:
            turn = run_turn(state, memory.base, text, new_llm(patience=65) if saved is None else Replay(saved), talk,
                            lambda *step: st.html(step_line(*step)))
        except LLMError as error:
            box.update(label="조율하지 못했어요", state="error")
            st.error(f"{error}. 추천은 바뀌지 않았어요.")
            return
    after = first(turn.state)
    change = "" if not turn.changed else f"{before} → {after}" if after != before else f"{after} 그대로"
    memory.talk = [*talk, {"role": "user", "text": text}, {"role": "assistant", "text": turn.reply, "steps": turn.steps, "change": change}]
    memory.state, memory.tuning = turn.state, turn.state.tuning
    st.rerun()


def ask_unsure(state: AgentState) -> None:
    """확신이 낮은 칸만 물어본다. 답하기 전에는 수업이 있는 것으로 계산한다."""
    unsure = [(key, i, c) for key, t in state.timetables.items() if key not in state.rejected
              for i, c in enumerate(t.classes) if c.confidence < LOW_CONFIDENCE and not class_problem(c)]
    if not unsure:
        return
    st.warning(f"잘 안 보이는 칸이 {len(unsure)}개 있어요. 지금은 수업으로 보고 계산했어요.")
    for key, i, item in unsure:
        text, answer = st.columns([2, 1], vertical_alignment="center")
        with answer.container(horizontal=True):  # 휴대폰에서도 두 버튼을 한 줄에 둔다
            yes, no = st.empty(), st.empty()
        text.text(f"{state.owners[key]} · {item.day} {item.start}~{item.end} {item.title}\n이 칸이 수업 맞나요?")
        if yes.button("예", key=f"yes-{memory.version}-{key}-{i}", width="stretch"):
            item.confidence = 1.0
        elif no.button("아니오", key=f"no-{memory.version}-{key}-{i}", width="stretch"):
            del state.timetables[key].classes[i]
        else:
            continue
        memory.version += 1
        recalculate(state)
        st.rerun()


def edit_people(state: AgentState) -> None:
    broken = [k for k in state.images if k in state.rejected or k in state.problems]
    changed = False
    with st.expander("사람별 인식 결과 확인·수정", expanded=bool(broken)):
        for key in state.images:
            table = state.timetables.get(key) or Timetable(owner=state.owners[key])
            name = st.text_input("이름", state.owners[key], key=f"name-{key}", max_chars=20).strip() or state.owners[key]
            if name != state.owners[key]:
                state.owners[key] = memory.names[key] = table.owner = name
                changed = True
            if key in state.rejected:
                st.error("지금은 계산에서 빠져 있어요. 아래 표에 수업을 적으면 다시 넣어요.")
            elif key in state.problems:
                st.warning("이 부분을 고쳐 주세요. " + " / ".join(state.problems[key]))
            before = pd.DataFrame([[c.day, c.start, c.end, c.title] for c in table.classes], columns=["요일", "시작", "종료", "수업"], dtype=str)
            # 편집기는 원본이 바뀌면 입력이 초기화되므로, 버전이 같은 동안 처음 원본을 그대로 쓴다.
            base = memory.setdefault(f"base-{memory.version}-{key}", before)
            after = st.data_editor(base, key=f"edit-{memory.version}-{key}", num_rows="dynamic", hide_index=True, width="stretch",
                                   column_config={"요일": st.column_config.SelectboxColumn(options=DAYS, required=True),
                                                  "시작": st.column_config.TextColumn(help="예: 09:00", required=True),
                                                  "종료": st.column_config.TextColumn(help="예: 10:15", required=True)})
            rows = [[cell.strip() for cell in row] for row in after.fillna("").astype(str).values.tolist()]
            rows = [row for row in rows if all(row[:3])]
            if rows == before.values.tolist():
                continue
            trust = {(c.day, c.start, c.end, c.title): c.confidence for c in table.classes}
            table.classes = [ClassItem(day=d, start=s, end=e, title=t, confidence=trust.get((d, s, e, t), 1.0))
                             for d, s, e, t in rows]
            state.timetables[key] = memory.known[key] = table
            state.rejected.pop(key, None)
            wrong = [f"{c.day} {c.start}~{c.end}: {class_problem(c)}" for c in table.classes if class_problem(c)]
            state.problems.pop(key, None)
            if wrong:
                state.problems[key] = wrong
            changed = True
    if changed:
        recalculate(state)
        st.rerun()


def show_result() -> None:
    state: AgentState = memory.state
    # 조건에 관한 안내는 조건 입력칸 바로 아래에 온다
    if memory.parsed.get("warning"):
        st.warning(memory.parsed["warning"])
    if state.people() and not state.top:
        st.warning("조건에 맞는 시간이 없어요. 바로 위 조건이나 설정에서 요일이나 시간 범위를 넓혀 보세요.")
    if memory.demo:
        st.caption("데모: 가상 팀원 4명의 저장된 인식 결과를 썼어요. 빈 시간 계산은 지금 실제로 한 거예요.")
    for reason in dict.fromkeys(state.rejected.values()):
        names = ", ".join(state.owners[k] for k, r in state.rejected.items() if r == reason)
        st.error(f"{names} 이미지는 계산에서 빠졌어요. {reason}")
    if any(READ_FAILED in reason for reason in state.rejected.values()) and st.button("못 읽은 이미지 다시 시도"):
        memory.signature = None
        st.rerun()
    if state.problems:
        st.warning(f"{', '.join(state.owners[k] for k in state.problems)}의 시간표에 이상한 칸이 있어요. 아래 표에서 고쳐 주세요.")
    ask_unsure(state)  # 답에 따라 추천이 바뀌므로 추천과 복사 버튼보다 먼저 묻는다
    if state.top:
        st.caption(f"적용한 조건: {state.constraints.summary()}")
        show_cards(state)
        copy_box(state.message)
        show_calendar(state)
    if state.people():
        show_talk(state)
        show_heatmap(state)
    edit_people(state)
    with st.status(memory.log["label"], state=memory.log["state"], expanded=False):
        for line in memory.log["lines"]:
            st.write(line)
    used = "저장된 인식 결과" if memory.demo else PROVIDER if memory.usage.calls else "사용 안 함"
    st.caption(f"처리: {used} · {memory.seconds:.1f}초 · 이미지는 저장하지 않아요.")


HERO = """<div class="hero"><div class="name">팀플 빈 시간 찾기</div>
<h1>시간표 캡처만 올리면<br><em>다 같이 되는 시간</em>이 나와요</h1>
<div class="less"><b>2클릭</b> <span>이면 단톡방에 보낼 문구까지 완성돼요</span></div></div>"""
TITLE = '<div class="hero small"><h1>팀플 빈 시간 찾기</h1></div>'  # 결과가 나온 뒤
STEPS = """<ol class="steps">
<li><span class="icon" aria-hidden="true">add_photo_alternate</span>캡처 올리기<small>여러 장을 한 번에</small></li>
<li><span class="icon" aria-hidden="true">event_available</span>빈 시간 계산<small>자동으로 비교</small></li>
<li><span class="icon" aria-hidden="true">content_copy</span>문구 복사<small>단톡방에 붙여 넣기</small></li></ol>"""


# --- 화면 ------------------------------------------------------------------
def view() -> str:
    """지금 보여 줄 화면. start는 첫 화면, fix는 추천이 없어 조건을 고쳐야 하는 결과, result는 추천이 있는 결과다."""
    return "start" if not memory.state else "result" if memory.state.top else "fix"


def inputs() -> tuple[list, bool, str]:
    """캡처와 조건을 받는다. 개인정보 안내는 업로드 칸 바로 위에 둔다."""
    with st.container(key="privacy"):
        if RELAY:
            st.info("이름·학번은 가리고 올려 주세요. 이 PC의 Claude Code 로그인으로 이미지를 Anthropic에 보내 읽고, 이 앱에는 저장하지 않아요. "
                    "본인이 쓸 때만 켜 주세요.", icon=":material/lock:")
        else:
            st.warning("이름·학번을 가린 캡처나 가상 시간표만 올려 주세요. 이미지는 Google Gemini API로 보내 읽고, 이 앱에는 저장하지 않아요. "
                       "무료 AI 등급이라 Google 제품 개선에 쓰이고 사람이 볼 수 있어요.", icon=":material/lock:")
    files = st.file_uploader(f"시간표 캡처를 끌어다 놓거나, Ctrl+V로 붙여 넣으세요 (최대 {MAX_IMAGES}장, 장당 {MAX_IMAGE_MB}MB)",
                             type=["png", "jpg", "jpeg", "webp"], accept_multiple_files=True, max_upload_size=MAX_IMAGE_MB)
    demo = st.button("샘플 시간표로 체험하기", icon=":material/play_circle:", width="stretch") if not files else False
    text = st.text_input("조건 (선택)", placeholder="예: 화요일 빼고 1시간 반 이상", max_chars=200)
    return files, demo, text


def main() -> None:
    defaults = sidebar()
    shown = view()
    st.html(HERO if shown == "start" else TITLE)
    progress = st.container()
    # 결과가 있으면 입력을 접어 추천이 첫 화면에 들어오게 한다. 접혀 있어도 Ctrl+V로 붙여 넣을 수 있다
    with st.container() if shown == "start" else st.expander("캡처·조건 바꾸기", expanded=shown == "fix"):
        files, demo, text = inputs()

    if demo:
        known = {}
        for path in sorted(DEMO.glob("*.json")):
            classes = json.loads(path.read_text(encoding="utf-8"))["classes"]
            known[path.stem] = Timetable(owner="", classes=[ClassItem(**c) for c in classes])
        memory.signature, memory.skipped = None, []
        start(dict.fromkeys(known, b""), known, text, defaults, demo=True, progress=progress)
        st.rerun()
    elif files:
        run_uploads(files, text, defaults, progress)
    elif memory.state and not memory.demo:  # 올린 파일을 모두 지웠다
        memory.state = memory.signature = None

    if memory.state:
        apply_condition(text, defaults)
    if view() != shown:  # 위쪽은 이미 그렸으므로, 화면이 바뀌면 처음부터 다시 그린다
        st.rerun()
    for problem in memory.skipped if files else []:
        st.warning(problem)
    if memory.state:
        show_result()
    elif not files:
        st.html(STEPS)
    paste_listener()
    usage_box()


def run_uploads(files: list, text: str, defaults: Constraints, progress) -> None:
    signature = tuple(f.file_id for f in files)
    if signature == memory.signature:
        return
    if len(files) > MAX_IMAGES:
        st.error(f"한 번에 {MAX_IMAGES}장까지 올릴 수 있어요. 지금 {len(files)}장이에요. 몇 장을 지워 주세요.")
        memory.state = memory.signature = None
        return
    images, skipped = {}, []
    for file in files:
        raw = file.getvalue()
        key = "img_" + hashlib.sha256(raw).hexdigest()[:10]
        if key in images:
            skipped.append(f"{file.name}: 같은 이미지가 두 번 올라와 한 번만 계산했어요.")
            continue
        try:
            images[key] = prepare_image(raw)
        except ValueError as error:
            skipped.append(f"{file.name}: {error}.")
    known = {k: memory.known[k] for k in images if k in memory.known}
    if len(images) > len(known) and not allowed(len(images) - len(known)):
        st.error("지금은 이미지를 더 읽을 수 없어요. 잠시 뒤에 조건을 바꾸거나 다시 올리면 이어서 읽어요."
                 + (" 아래는 앞서 만든 결과예요." if memory.state and not memory.demo else ""))
        return
    memory.skipped, memory.state = skipped, None
    if images:
        start(images, known, text, defaults, demo=False, progress=progress)
    memory.signature = signature  # 끝까지 돌았을 때만 처리한 것으로 본다
    if images:
        st.rerun()


main()
