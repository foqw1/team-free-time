"""골든셋 평가. 실행: uv run python eval.py --label 설정이름 [--limit 6] [--effort low|medium]

결과는 eval_results/날짜_설정.csv(이미지별)와 eval_results/summary.csv(설정 비교표)에 남는다.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv

from llm import LLM, Usage, model_name
from relay import ClaudeRelay, relay_model
from scheduler import ClassItem, Constraints, Timetable, find_common_slots, to_min
from tools import AgentState, prepare_image, run_tool

ROOT = Path(__file__).parent
OUT = ROOT / "eval_results"
TOLERANCE = 5  # 시작·종료가 모두 이 안에 들면 맞힌 칸(분)


def matched(truth: list[ClassItem], got: list[ClassItem]) -> int:
    left, hits = list(got), 0
    for want in truth:
        for item in left:
            if item.day == want.day and all(abs(to_min(a) - to_min(b)) <= TOLERANCE
                                            for a, b in ((item.start, want.start), (item.end, want.end))):
                left.remove(item)
                hits += 1
                break
    return hits


def evaluate(path: Path, effort: str, stop: list[str], provider: type[LLM] = LLM) -> dict:
    """앱과 같은 추출 → 검증 → 필요하면 재추출 1회를 이미지 1장에 적용한다."""
    answer = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    truth = [ClassItem(**c) for c in answer["classes"]]
    usage = Usage()
    state = AgentState(llm=provider(usage, effort, patience=3600), images={"x": prepare_image(path.read_bytes())}, owners={"x": path.stem})
    state.llm.down = stop[0] if stop else ""  # 하루 한도에 걸렸으면 남은 이미지는 요청하지 않는다
    began = time.monotonic()
    for _ in range(2):
        text, failed = run_tool(state, "extract_timetable", {"image_id": "x"})
        if failed:
            if state.llm.down:
                stop.append(state.llm.down)
            break
        run_tool(state, "validate_timetable", {"image_id": "x"})
        if "x" not in state.problems:
            break
    people = state.people()
    got = people[0].classes if people else []
    return {"image": path.stem, "variant": answer["variant"], "team": answer["team"], "truth": len(truth), "found": len(got),
            "hits": matched(truth, got), "reads": state.reads.get("x", 0),
            "seconds": round(time.monotonic() - began - state.llm.waited, 1),  # 분당 한도 때문에 기다린 시간은 뺀다
            "input_tokens": usage.input_tokens, "output_tokens": usage.output_tokens, "requests": usage.requests,
            "error": state.rejected.get("x", ""), "_truth": truth, "_got": got}


def team_scores(rows: list[dict]) -> tuple[int, int, float]:
    """(완전히 일치한 팀 수, 팀 수, 가능 인원까지 같은 30분 칸 비율)"""
    exact, cells = 0, []
    teams = sorted({r["team"] for r in rows})
    for team in teams:
        members = [r for r in rows if r["team"] == team]
        want, got = (find_common_slots([Timetable(owner=r["image"], classes=r[k]) for r in members], Constraints())
                     for k in ("_truth", "_got"))
        same = want["unavailable"] == got["unavailable"]
        everyone = (want["available"] == len(members)) == (got["available"] == len(members))
        exact += bool(everyone.all())
        cells += same.tolist()
    return exact, len(teams), sum(cells) / len(cells)


def save(detail: Path, rows: list[dict], summary: dict) -> None:
    OUT.mkdir(exist_ok=True)
    columns = [k for k in rows[0] if not k.startswith("_")]
    with detail.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    table = OUT / "summary.csv"
    is_new = not table.exists()
    with table.open("a", newline="", encoding="utf-8-sig" if is_new else "utf-8") as file:
        writer = csv.DictWriter(file, list(summary))
        if is_new:
            writer.writeheader()
        writer.writerow(summary)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--label", default="base")
    parser.add_argument("--limit", type=int, default=0, help="앞에서부터 이 수만큼만 평가")
    parser.add_argument("--effort", default="low", choices=["low", "medium", "high"])
    parser.add_argument("--provider", default="gemini", choices=["gemini", "claude-code"], help="claude-code는 이 PC의 로그인을 쓴다")
    args = parser.parse_args()
    provider, model = (ClaudeRelay, relay_model) if args.provider == "claude-code" else (LLM, model_name)
    load_dotenv(ROOT / ".env")

    paths = sorted((ROOT / "data" / "golden").glob("g*.png"))[: args.limit or None]
    began, stop = time.monotonic(), []
    with ThreadPoolExecutor(max_workers=6) as pool:
        rows = list(pool.map(lambda p: evaluate(p, args.effort, stop, provider), paths))
    total = {k: sum(r[k] for r in rows) for k in ("truth", "found", "hits", "input_tokens", "output_tokens", "requests")}
    exact, teams, cells = team_scores(rows)
    n = len(rows)
    summary = {
        "date": datetime.now().strftime("%Y-%m-%d %H:%M"), "label": args.label, "model": model(),
        "effort": args.effort, "images": n, "failed": sum(bool(r["error"]) for r in rows),
        "precision": round(total["hits"] / max(total["found"], 1), 4), "recall": round(total["hits"] / max(total["truth"], 1), 4),
        "teams_exact": f"{exact}/{teams}", "cells_equal": round(cells, 4),
        "sec_per_image": round(sum(r["seconds"] for r in rows) / n, 1),
        "tokens_in": round(total["input_tokens"] / n), "tokens_out": round(total["output_tokens"] / n),
        "requests": total["requests"],
    }
    detail = OUT / f"{datetime.now():%Y-%m-%d}_{args.label}.csv"
    if summary["failed"] < n:  # 전부 실패한 실행은 기록하지 않는다
        save(detail, rows, summary)
    for row in rows:
        mark = "OK " if row["hits"] == row["truth"] == row["found"] else "차이"
        print(f"{mark} {row['image']:<14} 정답 {row['truth']:>2} 인식 {row['found']:>2} 일치 {row['hits']:>2} "
              f"읽기 {row['reads']}회 {row['seconds']:>5}초 {row['error']}")
    print("\n".join(f"{k}: {v}" for k, v in summary.items()))
    saved = f"자세한 결과: {detail.relative_to(ROOT)}" if detail.exists() and summary["failed"] < n else "전부 실패해 저장하지 않음"
    print(f"전체 {time.monotonic() - began:.0f}초, {saved}")


if __name__ == "__main__":
    main()
