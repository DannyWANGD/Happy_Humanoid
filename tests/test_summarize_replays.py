from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path


def _load_module():
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "summarize_replays.py"
    spec = importlib.util.spec_from_file_location("summarize_replays", script_path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write_jsonl(path: Path, events: list[dict]) -> None:
    path.write_text("\n".join(json.dumps(event, ensure_ascii=False) for event in events), encoding="utf-8")


def test_row_uses_summary_and_plan_fields(tmp_path):
    module = _load_module()
    log_path = tmp_path / "walk.jsonl"
    _write_jsonl(
        log_path,
        [
            {
                "type": "plan",
                "plan": {
                    "task_plan": {
                        "goal": "向前走10步停下",
                        "steps": [{"skill": "walk_steps"}, {"skill": "stop"}],
                    }
                },
            },
            {
                "type": "summary",
                "summary": {
                    "peak_speed": 0.411,
                    "final_speed": 0.072,
                    "repairs": 0,
                    "collisions": 0,
                },
            },
        ],
    )

    row = module.row("基础-前进10步", log_path)

    assert row[:7] == ["基础-前进10步", "向前走10步停下", "walk_steps -> stop", "0.411", "0.072", "0", "0"]


def test_row_falls_back_to_step_task_metrics(tmp_path):
    module = _load_module()
    log_path = tmp_path / "obstacle.jsonl"
    _write_jsonl(
        log_path,
        [
            {
                "type": "plan",
                "plan": {
                    "task_plan": {
                        "goal": "走到绿色标点，过程中注意避开红色的箱子",
                        "steps": [{"skill": "navigate_to_marker"}],
                    }
                },
            },
            {
                "type": "step",
                "result": {
                    "skill_result": {
                        "metrics": {
                            "target_distance": 0.292481,
                            "rerouted": True,
                            "collision": False,
                        }
                    }
                },
            },
            {"type": "summary", "summary": {"final_speed": 0.027, "repairs": 0, "collisions": 0}},
        ],
    )

    row = module.row("高级-目标绕障", log_path)

    assert row[2] == "navigate_to_marker"
    assert row[4] == "0.027"
    assert row[8] == "0.292"
    assert row[9] == "true"


def test_discover_latest_logs_picks_newest_per_task(tmp_path):
    module = _load_module()
    old_log = tmp_path / "run_old.jsonl"
    new_log = tmp_path / "run_new.jsonl"
    turn_log = tmp_path / "run_turn.jsonl"
    _write_jsonl(
        old_log,
        [
            {
                "type": "plan",
                "plan": {"task_plan": {"goal": "向前走10步停下", "steps": [{"skill": "walk_steps"}]}},
            },
            {"type": "summary", "summary": {"peak_speed": 0.2}},
        ],
    )
    _write_jsonl(
        new_log,
        [
            {
                "type": "plan",
                "plan": {"task_plan": {"goal": "向前走10步停下", "steps": [{"skill": "walk_steps"}]}},
            },
            {"type": "summary", "summary": {"peak_speed": 0.4}},
        ],
    )
    _write_jsonl(
        turn_log,
        [
            {
                "type": "plan",
                "plan": {"task_plan": {"goal": "让机器人向左转90度并停下", "steps": [{"skill": "turn_yaw"}]}},
            },
            {"type": "summary", "summary": {"yaw_error_deg": 1.0}},
        ],
    )
    os.utime(old_log, (100.0, 100.0))
    os.utime(new_log, (200.0, 200.0))
    os.utime(turn_log, (150.0, 150.0))

    discovered = module.discover_latest_logs(tmp_path)

    assert ("基础-前进10步", new_log) in discovered
    assert ("基础-左转停止", turn_log) in discovered
    assert ("基础-前进10步", old_log) not in discovered


def test_discover_latest_logs_ignores_interrupted_logs(tmp_path):
    module = _load_module()
    interrupted = tmp_path / "run_interrupted.jsonl"
    complete = tmp_path / "run_complete.jsonl"
    _write_jsonl(
        interrupted,
        [
            {
                "type": "plan",
                "plan": {"task_plan": {"goal": "走到绿色标点，过程中注意避开红色的箱子", "steps": []}},
            }
        ],
    )
    _write_jsonl(
        complete,
        [
            {
                "type": "plan",
                "plan": {
                    "task_plan": {
                        "goal": "走到绿色标点，过程中注意避开红色的箱子",
                        "steps": [{"skill": "navigate_to_marker"}],
                    }
                },
            },
            {"type": "summary", "summary": {"target_distance": 0.3}},
        ],
    )
    os.utime(interrupted, (300.0, 300.0))
    os.utime(complete, (200.0, 200.0))

    discovered = module.discover_latest_logs(tmp_path)

    assert discovered == [("高级-目标绕障", complete)]
