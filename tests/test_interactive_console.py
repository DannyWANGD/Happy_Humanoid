from __future__ import annotations

from pathlib import Path

from happy_humanoid.interactive.console import ConsoleConfig, IsaacTwinConsole


def test_interactive_console_runs_fallback_task_and_replay(monkeypatch, tmp_path, capsys):
    inputs = iter(["向前走10步停下", ":replay latest", ":quit"])
    monkeypatch.setattr("builtins.input", lambda _: next(inputs))
    config = ConsoleConfig(
        backend="fallback",
        env_name="flat",
        gui=False,
        checkpoint=None,
        policy_format="rsl-rl",
        device="cpu",
        num_envs=1,
        max_replans=1,
        log_dir=str(tmp_path),
        use_llm=False,
        seed=7,
    )

    assert IsaacTwinConsole(config).run() == 0

    output = capsys.readouterr().out
    assert "[PLAN]" in output
    assert "[SUMMARY]" in output
    assert "[REPLAY]" in output
    assert list(Path(tmp_path).glob("*.jsonl"))
