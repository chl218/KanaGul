"""Minimal Ollama HTTP client. It only ever talks to the configured base URL."""

from typing import Protocol

import httpx

from audio_tool.translate.config import DEFAULT_OLLAMA_URL


class OllamaUnavailable(Exception):
    """Ollama could not be reached, timed out, or answered with an error."""


class ChatClient(Protocol):
    def chat_json(
        self, model: str, system: str, user: str, temperature: float = 0.2, schema: dict | None = None
    ) -> str: ...


class OllamaClient:
    def __init__(
        self,
        base_url: str = DEFAULT_OLLAMA_URL,
        timeout: float = 300.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        # trust_env=False: proxy variables (HTTP_PROXY, ALL_PROXY ...) must never route
        # transcripts off the machine; only the configured base URL is contacted.
        self._http = httpx.Client(base_url=base_url, timeout=timeout, transport=transport, trust_env=False)

    def _request(self, method: str, path: str, **kwargs) -> dict:
        try:
            resp = self._http.request(method, path, **kwargs)
        except httpx.HTTPError as e:
            raise OllamaUnavailable(f"Ollama request to {path} failed: {type(e).__name__}") from e
        if resp.status_code >= 400:
            raise OllamaUnavailable(f"Ollama answered HTTP {resp.status_code} for {path}")
        try:
            data = resp.json()
        except ValueError as e:
            raise OllamaUnavailable(f"Ollama sent a non-JSON reply for {path}") from e
        if not isinstance(data, dict):
            raise OllamaUnavailable(f"Ollama sent an unexpected reply for {path}")
        return data

    def list_models(self) -> dict[str, int]:
        """Installed models: name -> size in bytes."""
        data = self._request("GET", "/api/tags")
        try:
            return {m["name"]: int(m["size"]) for m in data["models"]}
        except (KeyError, TypeError, ValueError) as e:
            raise OllamaUnavailable("Ollama sent an unexpected model list") from e

    def chat_json(
        self, model: str, system: str, user: str, temperature: float = 0.2, schema: dict | None = None
    ) -> str:
        """Chat once and return the reply text. `schema` (a JSON schema) turns on structured output."""
        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "stream": False,
            "think": False,
            "format": schema if schema is not None else "json",
            "options": {"temperature": temperature},
        }
        data = self._request("POST", "/api/chat", json=payload)
        content = data.get("message", {}).get("content") if isinstance(data.get("message"), dict) else None
        if not isinstance(content, str):
            raise OllamaUnavailable("Ollama chat reply had no message content")
        return content

    def unload(self, model: str) -> None:
        """Free the model's memory right away."""
        self._request("POST", "/api/generate", json={"model": model, "keep_alive": 0})
