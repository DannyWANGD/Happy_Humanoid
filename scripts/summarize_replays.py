#!/usr/bin/env python3
"""Print report-ready Markdown summaries from replay JSONL logs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


TASK_ORDER = [
    "基础-前进10步",
    "基础-平稳起立",
    "基础-左转停止",
    "进阶-超速修正",
    "高级-目标绕障",
]

CURATED_LOGS = [
    ("基础-前进10步", Path("logs/run_20260708T071948Z.jsonl")),
    ("基础-平稳起立", Path("logs/run_20260708T072719Z.jsonl")),
    ("基础-左转停止", Path("logs/run_20260708T073216Z.jsonl")),
    ("进阶-超速修正", Path("logs/run_20260708T072229Z.jsonl")),
    ("高级-目标绕障", Path("logs/run_20260708T072045Z.jsonl")),
]


def read_events(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def latest_summary(events: list[dict[str, Any]]) -> dict[str, Any]:
    for event in reversed(events):
        if event.get("type") == "summary":
            return dict(event.get("summary", {}))
    return {}


def task_metrics(events: list[dict[str, Any]]) -> dict[str, Any]:
    metrics: dict[str, Any] = {}
    keys = (
        "yaw_error_deg",
        "target_yaw_deg",
        "target_distance",
        "path_length",
        "rerouted",
        "min_obstacle_distance",
        "steps_completed",
        "distance",
        "collision",
    )
    for event in events:
        if event.get("type") != "step":
            continue
        payload = event.get("result", {}).get("skill_result", {}).get("metrics", {})
        for key in keys:
            if key in payload:
                metrics[key] = payload[key]
    return metrics


def latest_goal(events: list[dict[str, Any]]) -> str:
    for event in events:
        if event.get("type") == "plan":
            return str(event.get("plan", {}).get("task_plan", {}).get("goal", ""))
    return ""


def latest_attempts(events: list[dict[str, Any]]) -> int:
    for event in reversed(events):
        if event.get("type") == "summary":
            return int(event.get("attempts", 0))
    return 0


def skills(events: list[dict[str, Any]]) -> str:
    plan_skills: list[str] = []
    for event in events:
        if event.get("type") != "plan":
            continue
        steps = event.get("plan", {}).get("task_plan", {}).get("steps", [])
        plan_skills.extend(str(step.get("skill", "")) for step in steps if step.get("skill"))
    return " -> ".join(plan_skills)


def classify(events: list[dict[str, Any]]) -> str | None:
    goal = latest_goal(events)
    plan_skills = skills(events)
    text = f"{goal} {plan_skills}".replace(" ", "").lower()
    summary = latest_summary(events)

    if any(token in text for token in ["绿色", "红色", "障碍", "箱子", "marker", "obstacle", "navigate_to_marker"]):
        return "高级-目标绕障"
    if (
        "速度超过" in text
        or "1m/s" in text
        or "overspeed" in text
        or bool(summary.get("speed_violation_repaired"))
        or latest_attempts(events) > 0
    ):
        return "进阶-超速修正"
    if "turn_yaw" in text or "左转" in text or "90" in text:
        return "基础-左转停止"
    if "walk_steps" in text or "10步" in text:
        return "基础-前进10步"
    if "stand_up" in text or ("起立" in text and "蹲" not in text):
        return "基础-平稳起立"
    return None


def discover_latest_logs(log_dir: Path) -> list[tuple[str, Path]]:
    best: dict[str, tuple[float, Path]] = {}
    for path in sorted(log_dir.glob("run_*.jsonl")):
        try:
            events = read_events(path)
        except (OSError, json.JSONDecodeError):
            continue
        if not latest_summary(events):
            continue
        label = classify(events)
        if label is None:
            continue
        mtime = path.stat().st_mtime
        if label not in best or mtime > best[label][0]:
            best[label] = (mtime, path)
    return [(label, best[label][1]) for label in TASK_ORDER if label in best]


def fmt(value: Any, default: str = "-") -> str:
    if value is None:
        return default
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return f"{value:.3f}"
    return str(value)


def row(label: str, path: Path) -> list[str]:
    events = read_events(path)
    summary = latest_summary(events)
    metrics = task_metrics(events)
    return [
        label,
        latest_goal(events) or "-",
        skills(events) or "-",
        fmt(summary.get("peak_speed", summary.get("max_speed"))),
        fmt(summary.get("final_speed")),
        fmt(summary.get("repairs")),
        fmt(summary.get("collisions")),
        fmt(summary.get("yaw_error_deg", metrics.get("yaw_error_deg"))),
        fmt(summary.get("target_distance", metrics.get("target_distance"))),
        fmt(summary.get("rerouted", metrics.get("rerouted"))),
        str(path),
    ]


def print_table(rows: list[list[str]]) -> None:
    headers = [
        "任务",
        "自然语言输入",
        "技能计划",
        "峰值速度",
        "最终速度",
        "修正次数",
        "碰撞",
        "角度误差",
        "目标距离",
        "绕障",
        "日志",
    ]
    print("| " + " | ".join(headers) + " |")
    print("|" + "|".join(["---"] * len(headers)) + "|")
    for values in rows:
        safe_values = [value.replace("|", "/") for value in values]
        print("| " + " | ".join(safe_values) + " |")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize replay logs as Markdown.")
    parser.add_argument("--log-dir", default="logs", help="Directory to scan when no explicit logs are given.")
    parser.add_argument(
        "logs",
        nargs="*",
        help="Optional log paths. If omitted, the newest run_*.jsonl per task category is used.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.logs:
        candidates = [(Path(path).stem, Path(path)) for path in args.logs]
    else:
        candidates = discover_latest_logs(Path(args.log_dir))
        if not candidates:
            candidates = CURATED_LOGS

    rows: list[list[str]] = []
    missing: list[Path] = []
    for label, path in candidates:
        if path.exists():
            rows.append(row(label, path))
        else:
            missing.append(path)

    print_table(rows)
    if missing:
        print()
        print("Missing logs:")
        for path in missing:
            print(f"- {path}")
    return 1 if missing else 0


if __name__ == "__main__":
    raise SystemExit(main())
