"""팀플 빈 시간 찾기: 캡처를 올리면 추천 시간과 단톡 문구까지 한 번에 만든다."""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from contextlib import nullcontext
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
from llm import LLM, PACE, Usage
from scheduler import DAYS, WEEKDAYS, ClassItem, Constraints, Timetable, recommend, to_text
from tools import (CONDITION_WARNING, LOW_CONFIDENCE, MAX_IMAGE_MB, MAX_IMAGES, READ_FAILED, AgentState, class_problem, clear_rules, draft_message,
                   parse_constraints, prepare_image)

# 새로 읽는 이미지(조건 해석은 1장으로 침) 수의 상한. 세션 상한은 새로고침으로 풀리므로 서버 상한이 실제 방어선이다.
SESSION_PER_MINUTE = 20
SERVER_PER_MINUTE = 80
SERVER_PER_DAY = 1000
BLUES = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
DEMO = Path(__file__).parent / "data" / "demo"

load_dotenv()
st.set_page_config(page_title="팀플 빈 시간 찾기", page_icon="🗓️", layout="centered")
st.markdown("""<style>
.block-container { padding-top: 2.5rem; max-width: 860px; }
h1 { font-size: 2rem !important; word-break: keep-all; }
.badge { display: inline-block; padding: .45rem .9rem; border-radius: 99px; background: #e8f1fc; color: #0e3d7e; font-weight: 700; }
.badge s { color: #5b6675; font-weight: 500; }
[data-testid="stFileUploaderDropzone"] { min-height: 170px; flex-direction: column; justify-content: center; align-items: center;
  gap: .75rem; border: 2px dashed #9dc8f7; text-align: center; }
[data-testid="stFileUploaderDropzone"] button p { font-size: 0; }
[data-testid="stFileUploaderDropzone"] button p::after { content: "캡처 고르기"; font-size: 1rem; }
[data-testid="stFileUploaderDropzoneInstructions"] { flex: 0 0 auto; margin: 0; }
.when { font-size: 1.35rem; font-weight: 800; line-height: 1.35; }
.sub { color: #5b6675; font-size: .88rem; word-break: keep-all; }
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
                   "demo": False, "seconds": 0.0, "usage": Usage(), "skipped": [], "parsed": {}}.items():
    memory.setdefault(key, value)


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
def recompute() -> None:
    """이미지를 다시 읽지 않고 추천과 문구만 새로 만든다."""
    state: AgentState = memory.state
    people = state.people()
    state.slots, state.top, state.note = recommend(people, state.constraints) if people else (None, [], "")
    state.message = draft_message(state.top)


def apply_condition(text: str, defaults: Constraints) -> None:
    """조건 문장이나 기본값이 바뀌었을 때만 다시 해석한다."""
    state: AgentState = memory.state
    key = (text, defaults.model_dump_json())
    if key == memory.parsed.get("key"):
        return
    memory.parsed = {"key": key, "warning": ""}
    try:
        new = text.strip() and text.strip() not in memory.requests and not clear_rules(text) and not memory.demo
        llm = LLM(memory.usage, patience=65) if new and allowed(1) else None
        with st.spinner("조건을 해석하는 중… 무료 등급의 분당 한도에 걸리면 1분쯤 기다려요.") if llm else nullcontext():
            state.constraints = parse_constraints(text, defaults, llm, memory.requests)
    except ValueError:
        state.constraints = defaults
        memory.parsed["warning"] = CONDITION_WARNING
    recompute()


def start(images: dict[str, bytes], known: dict[str, Timetable], text: str, defaults: Constraints, demo: bool) -> None:
    memory.usage, memory.demo = Usage(), demo
    llm = None if demo else LLM(memory.usage)
    began, running = time.monotonic(), []
    with st.status("🤖 에이전트가 일하는 중…", expanded=True) as box:
        if demo:
            st.write("📂 저장된 인식 결과를 불러왔어요.")
        elif len(images) > len(known) and (wait := PACE.expected_wait(len(images) - len(known) + 2)) > 5:  # 루프 요청 2회
            st.write(f"⏳ 무료 등급의 분당 한도에 맞춰 나눠 읽어요. 읽는 시간 말고도 {wait:.0f}초쯤 더 기다려요.")
        try:
            state = run_agent(images, text, llm=llm, owners=name_people(images), defaults=defaults, known=known,
                              notify=st.write, requests=memory.requests, on_start=running.append)
        finally:  # 도는 중에 화면을 건드려 처음부터 다시 돌더라도, 이미 읽은 이미지는 또 읽지 않는다
            for key, table in running[0].timetables.items() if running else ():
                if key not in running[0].rejected and key not in running[0].problems:
                    memory.known[key] = table
        memory.seconds = time.monotonic() - began
        done = "✅ 완료" if state.message else "⚠️ 추천 시간을 만들지 못했어요"
        box.update(label=f"{done} · {memory.seconds:.1f}초", state="complete" if state.message else "error", expanded=False)
    memory.state = state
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
        st.write(f"Gemini 요청: {usage.requests}회")
        st.write(f"토큰: 입력 {usage.input_tokens:,} / 출력 {usage.output_tokens:,}")


# --- 결과 ------------------------------------------------------------------
def show_cards(state: AgentState) -> None:
    st.subheader("추천 시간 TOP 3")
    if state.note:
        st.info(state.note)
    for number, (column, slot) in enumerate(zip(st.columns(3), state.top), 1):
        with column, st.container(border=True):
            who = f"⚠️ {', '.join(slot['missing'])} 불가" if slot["missing"] else "✅ 전원 가능"
            st.caption(f"{number}순위")
            st.html(f'<div class="when">{slot["day"]}요일<br>{slot["start"]}~{slot["end"]}</div>')
            st.write(f"{who} ({slot['available']}/{slot['people']}명)")
            if (slot["range_start"], slot["range_end"]) != (slot["start"], slot["end"]):
                st.caption(f"{slot['range_start']}~{slot['range_end']} 안에서 옮겨도 돼요")


def show_calendar(state: AgentState) -> None:
    if not secret("auth") or not st.user.is_logged_in:
        return
    st.markdown("**이 일정으로 등록할까요?**")
    st.caption("버튼을 누르면 내 Google 캘린더에 '팀플 회의'가 바로 만들어져요.")
    for number, (column, slot) in enumerate(zip(st.columns(3), state.top)):
        begin, _ = next_times(slot)
        label = f"📅 {begin.month}/{begin.day}({slot['day']}) {slot['start']}~{slot['end']} 등록"
        done = f"event-{begin.isoformat()}-{slot['end']}"
        if column.button(label, key=f"cal{number}", disabled=done in memory):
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


def show_heatmap(state: AgentState) -> None:
    st.subheader("요일별 가능 인원")
    slots, people = state.slots, len(state.people())
    if slots is None or slots.empty:
        return
    table = slots.pivot(index="start", columns="day", values="available")
    table = table[[d for d in DAYS if d in table.columns]]
    owners = [t.owner for t in state.people()]
    names = slots.assign(names=slots["unavailable"].map(lambda out: ", ".join(owners[i] for i in out) or "없음")).pivot(
        index="start", columns="day", values="names")[table.columns]
    rows = [to_text(m) for m in table.index]
    figure = px.imshow(table.to_numpy(), x=list(table.columns), y=rows, zmin=0, zmax=people, aspect="auto",
                       color_continuous_scale=BLUES, labels={"color": "가능 인원"})
    figure.update_traces(xgap=2, ygap=2, customdata=names.to_numpy(),
                         hovertemplate=f"%{{x}} %{{y}}부터 30분<br>가능 %{{z}}/{people}명<br>불가: %{{customdata}}<extra></extra>")
    figure.update_xaxes(side="top", fixedrange=True, title=None)
    figure.update_yaxes(tickvals=rows[::2], fixedrange=True, title=None)
    figure.update_layout(height=max(320, 20 * len(rows) + 60), margin=dict(l=0, r=0, t=30, b=0),
                         coloraxis_colorbar=dict(title="명", tickmode="linear", tick0=0, dtick=1, thickness=12))
    st.plotly_chart(figure, width="stretch", config={"displayModeBar": False})
    st.caption(f"진할수록 가능한 사람이 많아요. 가장 진한 칸은 {people}명 모두 가능한 시간이에요.")


def ask_unsure(state: AgentState) -> None:
    """확신이 낮은 칸만 물어본다. 답하기 전에는 수업이 있는 것으로 계산한다."""
    unsure = [(key, i, c) for key, t in state.timetables.items() if key not in state.rejected
              for i, c in enumerate(t.classes) if c.confidence < LOW_CONFIDENCE and not class_problem(c)]
    if not unsure:
        return
    st.warning(f"잘 안 보이는 칸이 {len(unsure)}개 있어요. 지금은 수업으로 보고 계산했어요.")
    for key, i, item in unsure:
        text, yes, no = st.columns([4, 1, 1], vertical_alignment="center")
        text.text(f"{state.owners[key]} · {item.day} {item.start}~{item.end} {item.title}\n이 칸이 수업 맞나요?")
        if yes.button("예", key=f"yes-{memory.version}-{key}-{i}", width="stretch"):
            item.confidence = 1.0
        elif no.button("아니오", key=f"no-{memory.version}-{key}-{i}", width="stretch"):
            del state.timetables[key].classes[i]
        else:
            continue
        memory.version += 1
        recompute()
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
        recompute()
        st.rerun()


def show_result() -> None:
    state: AgentState = memory.state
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
    if memory.parsed.get("warning"):
        st.warning(memory.parsed["warning"])
    if state.top:
        st.caption(f"적용한 조건: {state.constraints.summary()}")
        show_cards(state)
        copy_box(state.message)
        show_calendar(state)
    elif state.people():
        st.warning("조건에 맞는 시간이 없어요. 위 조건에서 요일이나 시간 범위를 넓혀 보세요.")
    ask_unsure(state)
    if state.people():
        show_heatmap(state)
    edit_people(state)
    used = "Gemini" if memory.usage.calls else ("저장된 인식 결과" if memory.demo else "사용 안 함")
    st.caption(f"처리: {used} · {memory.seconds:.1f}초 · 이미지는 저장하지 않아요.")


# --- 화면 ------------------------------------------------------------------
def main() -> None:
    defaults = sidebar()
    st.title("🗓️ 팀플 빈 시간 찾기")
    st.write("시간표 캡처만 올리면 다 같이 되는 시간과 단톡 문구까지 만들어 드려요.")
    st.html('<span class="badge"><s>기존 방식 10단계</s> → 지금 2클릭</span>')

    text = st.text_input("조건 (선택)", placeholder="예: 화요일 빼고 1시간 반 이상", max_chars=200)
    st.warning("이름·학번을 가린 캡처나 가상 시간표만 올려 주세요. 무료 AI 등급이라 올린 이미지는 Google 제품 개선에 쓰이고 "
               "사람이 볼 수 있어요.", icon="🔒")
    files = st.file_uploader(f"시간표 캡처를 끌어다 놓거나, Ctrl+V로 붙여 넣으세요 (최대 {MAX_IMAGES}장, 장당 {MAX_IMAGE_MB}MB)",
                             type=["png", "jpg", "jpeg", "webp"], accept_multiple_files=True, max_upload_size=MAX_IMAGE_MB)
    paste_listener()
    st.caption("이미지는 인식을 위해 Google Gemini API로 전송되고, 이 앱에는 저장되지 않아요.")
    demo = st.button("샘플 시간표로 체험하기", width="stretch") if not files else False

    if demo:
        known = {}
        for path in sorted(DEMO.glob("*.json")):
            classes = json.loads(path.read_text(encoding="utf-8"))["classes"]
            known[path.stem] = Timetable(owner="", classes=[ClassItem(**c) for c in classes])
        memory.signature, memory.skipped = None, []
        start(dict.fromkeys(known, b""), known, text, defaults, demo=True)
    elif files:
        run_uploads(files, text, defaults)
    elif memory.state and not memory.demo:  # 올린 파일을 모두 지웠다
        memory.state = memory.signature = None

    for problem in memory.skipped if files else []:
        st.warning(problem)
    if memory.state:
        apply_condition(text, defaults)
        show_result()
    usage_box()


def run_uploads(files: list, text: str, defaults: Constraints) -> None:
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
        start(images, known, text, defaults, demo=False)
    memory.signature = signature  # 끝까지 돌았을 때만 처리한 것으로 본다


main()
