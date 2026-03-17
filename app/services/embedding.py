from __future__ import annotations

from typing import Any

import httpx


class OllamaEmbeddingService:
    _http_client: httpx.AsyncClient | None = None

    def __init__(
        self,
        base_url: str,
        model: str,
        enabled: bool = True,
        timeout_seconds: float = 20.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.enabled = bool(enabled)
        self.timeout_seconds = timeout_seconds

    def _client(self) -> httpx.AsyncClient:
        if OllamaEmbeddingService._http_client is None or OllamaEmbeddingService._http_client.is_closed:
            OllamaEmbeddingService._http_client = httpx.AsyncClient(
                timeout=self.timeout_seconds,
                limits=httpx.Limits(max_keepalive_connections=4, max_connections=8),
            )
        return OllamaEmbeddingService._http_client

    async def health_check(self) -> tuple[bool, str]:
        if not self.enabled:
            return True, "embedding disabled"
        try:
            response = await self._client().get(f"{self.base_url}/api/tags", timeout=5.0)
            response.raise_for_status()
            return True, f"embedding endpoint ready ({self.model})"
        except Exception as exc:
            return False, f"embedding unavailable: {exc}"

    async def embed_text(self, text: str) -> list[float]:
        if not self.enabled:
            return []
        cleaned = (text or "").strip()
        if not cleaned:
            return []

        # Path 1: /api/embeddings
        try:
            response = await self._client().post(
                f"{self.base_url}/api/embeddings",
                json={"model": self.model, "prompt": cleaned},
                timeout=self.timeout_seconds,
            )
            response.raise_for_status()
            data = response.json()
            vector = data.get("embedding") or []
            if isinstance(vector, list) and vector:
                return [float(v) for v in vector]
        except Exception:
            pass

        # Path 2: /api/embed (newer Ollama API)
        response = await self._client().post(
            f"{self.base_url}/api/embed",
            json={"model": self.model, "input": cleaned},
            timeout=self.timeout_seconds,
        )
        response.raise_for_status()
        data: dict[str, Any] = response.json()
        vectors = data.get("embeddings") or []
        if not vectors:
            return []
        first = vectors[0]
        if not isinstance(first, list):
            return []
        return [float(v) for v in first]

    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        result: list[list[float]] = []
        for text in texts:
            result.append(await self.embed_text(text))
        return result
