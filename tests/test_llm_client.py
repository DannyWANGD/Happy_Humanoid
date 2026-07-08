import json

from happy_humanoid.agent.llm_client import LLMClient, _response_text_candidates


def test_llm_client_reads_codex_config(monkeypatch, tmp_path):
    (tmp_path / "config.toml").write_text(
        '\n'.join(
            [
                'model_provider = "OpenAI"',
                'model = "gpt-5.5"',
                "",
                "[model_providers.OpenAI]",
                'base_url = "https://example.invalid"',
                'wire_api = "responses"',
            ]
        ),
        encoding="utf-8",
    )
    (tmp_path / "auth.json").write_text(json.dumps({"OPENAI_API_KEY": "fake-key"}), encoding="utf-8")
    monkeypatch.setenv("CODEX_HOME", str(tmp_path))
    monkeypatch.delenv("LLM_MODEL", raising=False)
    monkeypatch.delenv("LLM_BASE_URL", raising=False)
    monkeypatch.delenv("LLM_WIRE_API", raising=False)
    monkeypatch.delenv("LLM_ENDPOINT", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("LLM_API_KEY", raising=False)

    client = LLMClient()

    assert client.enabled
    assert client.model == "gpt-5.5"
    assert client.wire_api == "responses"
    assert client.endpoint == "https://example.invalid/v1/responses"


def test_llm_client_environment_overrides_codex_config(monkeypatch, tmp_path):
    (tmp_path / "config.toml").write_text(
        'model_provider = "OpenAI"\nmodel = "codex-model"\n[model_providers.OpenAI]\nbase_url = "https://codex.invalid"\n',
        encoding="utf-8",
    )
    (tmp_path / "auth.json").write_text(json.dumps({"OPENAI_API_KEY": "codex-key"}), encoding="utf-8")
    monkeypatch.setenv("CODEX_HOME", str(tmp_path))
    monkeypatch.setenv("LLM_MODEL", "override-model")
    monkeypatch.setenv("LLM_BASE_URL", "https://override.invalid/v1")
    monkeypatch.setenv("LLM_WIRE_API", "chat_completions")

    client = LLMClient()

    assert client.model == "override-model"
    assert client.wire_api == "chat_completions"
    assert client.endpoint == "https://override.invalid/v1/chat/completions"


def test_response_text_candidates_supports_responses_payload():
    payload = {
        "output": [
            {
                "content": [
                    {"type": "output_text", "text": '{"task_plan": {"goal": "x", "steps": []}}'},
                ]
            }
        ]
    }

    assert _response_text_candidates(payload) == ['{"task_plan": {"goal": "x", "steps": []}}']
