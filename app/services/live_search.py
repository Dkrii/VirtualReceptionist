from __future__ import annotations

import asyncio

try:
    from ddgs import DDGS
except ImportError:
    try:
        from duckduckgo_search import DDGS  # type: ignore[no-redef]
    except ImportError:  # pragma: no cover
        DDGS = None  # type: ignore[assignment]


class LiveSearchService:
    def __init__(
        self,
        enabled: bool = True,
        max_results: int = 5,
        timeout_seconds: float = 12.0,
    ) -> None:
        self.enabled = enabled
        self.max_results = max(1, max_results)
        self.timeout_seconds = timeout_seconds

    async def health_check(self) -> tuple[bool, str]:
        if not self.enabled:
            return True, "live search disabled"
        if DDGS is None:
            return False, "duckduckgo_search package not installed"
        return True, "live search ready"

    async def search_context(self, query: str) -> str | None:
        if not self.enabled or DDGS is None:
            return None
        cleaned = query.strip()
        if not cleaned:
            return None
        try:
            results = await asyncio.wait_for(
                asyncio.to_thread(self._search_sync, cleaned),
                timeout=self.timeout_seconds,
            )
        except Exception:
            return None

        if not results:
            return None

        lines: list[str] = []
        for idx, item in enumerate(results, start=1):
            title = str(item.get("title", "")).strip()
            body = str(item.get("body", "")).strip()
            href = str(item.get("href", "")).strip()
            if not (title or body):
                continue
            fragment = f"{idx}. {title}. {body}"
            if href:
                fragment += f" (source: {href})"
            lines.append(fragment)
        if not lines:
            return None
        return "\n".join(lines)

    def _search_sync(self, query: str) -> list[dict]:
        assert DDGS is not None
        with DDGS() as ddgs:
            raw = ddgs.text(query, max_results=self.max_results)
            return list(raw)

