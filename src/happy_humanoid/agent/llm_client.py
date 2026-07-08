"""Optional Codex/OpenAI-compatible LLM client.

The project deliberately keeps LLM access optional so demos can run without
network access or paid keys.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import urllib.error
import urllib.request
from dataclasses import dataclass


def _load_toml(path: Path) -> dict:
    if not path.exists():
        return {}
    try:
        import tomllib

        with path.open("rb") as file:
            return tomllib.load(file)
    except (OSError, ValueError, ModuleNotFoundError):
        return _load_simple_codex_toml(path)


def _load_simple_codex_toml(path: Path) -> dict:
    """Tiny TOML fallback for the Codex config keys this client needs."""
    data: dict[str, object] = {}
    section: list[str] = []
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return data

    for raw_line in lines:
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("[") and line.endswith("]"):
            section = [part.strip('"') for part in line.strip("[]").split(".")]
            cursor = data
            for part in section:
                cursor = cursor.setdefault(part, {})  # type: ignore[assignment]
            continue
        if "=" not in line:
            continue
        key, raw_value = [part.strip() for part in line.split("=", 1)]
        value: object = raw_value
        if raw_value.startswith('"') and raw_value.endswith('"'):
            value = raw_value[1:-1]
        elif raw_value.lower() in {"true", "false"}:
            value = raw_value.lower() == "true"

        cursor = data
        for part in section:
            cursor = cursor.setdefault(part, {})  # type: ignore[assignment]
        cursor[key] = value  # type: ignore[index]
    return data


@dataclass(frozen=True)
class CodexLLMConfig:
    model: str | None = None
    base_url: str | None = None
    wire_api: str | None = None
    api_key: str | None = None


def _read_codex_config() -> CodexLLMConfig:
    codex_home = Path(os.getenv("CODEX_HOME", Path.home() / ".codex"))
    config = _load_toml(codex_home / "config.toml")

    model = _as_str(config.get("model"))
    provider_name = _as_str(config.get("model_provider"))
    provider_config = {}
    providers = config.get("model_providers")
    if isinstance(providers, dict) and provider_name:
        provider_config = providers.get(provider_name, {})
        if not isinstance(provider_config, dict):
            provider_config = {}

    auth = {}
    try:
        auth = json.loads((codex_home / "auth.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        auth = {}

    return CodexLLMConfig(
        model=model,
        base_url=_as_str(provider_config.get("base_url")),
        wire_api=_as_str(provider_config.get("wire_api")),
        api_key=_as_str(auth.get("OPENAI_API_KEY")),
    )


def _as_str(value: object) -> str | None:
    return value if isinstance(value, str) and value else None


def _join_endpoint(base_url: str, wire_api: str) -> str:
    base = base_url.rstrip("/")
    if wire_api == "responses":
        return f"{base}/v1/responses" if not base.endswith("/v1") else f"{base}/responses"
    return f"{base}/v1/chat/completions" if not base.endswith("/v1") else f"{base}/chat/completions"


@dataclass
class LLMClient:
    endpoint: str | None = None
    model: str | None = None
    wire_api: str | None = None
    timeout_s: float = 20.0

    def __post_init__(self) -> None:
        codex = _read_codex_config()
        model = os.getenv("LLM_MODEL") or self.model or codex.model or "gpt-4.1-mini"
        wire_api = os.getenv("LLM_WIRE_API") or self.wire_api or codex.wire_api or "chat_completions"
        base_url = os.getenv("LLM_BASE_URL") or codex.base_url or "https://api.openai.com"
        endpoint = os.getenv("LLM_ENDPOINT") or self.endpoint or _join_endpoint(base_url, wire_api)

        self.model = model
        self.wire_api = wire_api
        self.endpoint = endpoint

    @property
    def enabled(self) -> bool:
        return bool(self._api_key())

    def complete_json(self, prompt: str) -> dict | None:
        api_key = self._api_key()
        if not api_key:
            return None

        if self.wire_api == "responses":
            return self._complete_json_responses(prompt, api_key)
        return self._complete_json_chat(prompt, api_key)

    def _api_key(self) -> str | None:
        codex = _read_codex_config()
        return os.getenv("OPENAI_API_KEY") or os.getenv("LLM_API_KEY") or codex.api_key

    def _complete_json_chat(self, prompt: str, api_key: str) -> dict | None:
        body = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.2,
            "response_format": {"type": "json_object"},
        }
        payload = self._post_json(body, api_key)
        if payload is None:
            return None

        try:
            content = payload["choices"][0]["message"]["content"]
            return json.loads(content)
        except (KeyError, IndexError, json.JSONDecodeError, TypeError):
            return None

    def _complete_json_responses(self, prompt: str, api_key: str) -> dict | None:
        body = {
            "model": self.model,
            "input": prompt,
        }
        payload = self._post_json(body, api_key)
        if payload is None:
            return None

        for content in _response_text_candidates(payload):
            try:
                return json.loads(content)
            except json.JSONDecodeError:
                continue
        return None

    def _post_json(self, body: dict, api_key: str) -> dict | None:
        request = urllib.request.Request(
            self.endpoint or "",
            data=json.dumps(body).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_s) as response:
                return json.loads(response.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError):
            return None


def _response_text_candidates(payload: dict) -> list[str]:
    candidates: list[str] = []
    output_text = payload.get("output_text")
    if isinstance(output_text, str):
        candidates.append(output_text)

    output = payload.get("output")
    if isinstance(output, list):
        for item in output:
            if not isinstance(item, dict):
                continue
            content = item.get("content")
            if not isinstance(content, list):
                continue
            for block in content:
                if not isinstance(block, dict):
                    continue
                text = block.get("text")
                if isinstance(text, str):
                    candidates.append(text)
    return candidates
