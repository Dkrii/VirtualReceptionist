from __future__ import annotations

import math
import re
import time
from collections import OrderedDict
from dataclasses import dataclass


_STOP_WORDS: frozenset[str] = frozenset(
    {
        "apa",
        "yang",
        "di",
        "ke",
        "dan",
        "atau",
        "ini",
        "itu",
        "ada",
        "ya",
        "dong",
        "sih",
        "kah",
        "lah",
        "nih",
        "deh",
        "bisa",
        "tolong",
        "boleh",
        "mohon",
        "apakah",
        "bagaimana",
    }
)

_PHRASE_NORMALIZATION: tuple[tuple[str, str], ...] = (
    ("kamar kecil", "toilet"),
    ("rest room", "toilet"),
    ("restroom", "toilet"),
    ("wc", "toilet"),
    ("musola", "mushola"),
    ("sholat", "mushola"),
    ("jam buka", "jam operasional"),
    ("jam tutup", "jam operasional"),
    ("kantor", "perusahaan"),
)

_ROUTE_HINTS: dict[str, frozenset[str]] = {
    "faq_static": frozenset(
        {
            "toilet",
            "mushola",
            "parkir",
            "kantin",
            "wifi",
            "jam",
            "operasional",
            "alamat",
            "kontak",
            "telepon",
        }
    ),
    "direction": frozenset(
        {
            "dimana",
            "lokasi",
            "arah",
            "lantai",
            "ruang",
            "toilet",
            "mushola",
            "parkir",
            "lobby",
        }
    ),
    "company_info": frozenset(
        {
            "profil",
            "perusahaan",
            "sejarah",
            "produk",
            "manufacture",
            "manufaktur",
            "otomotif",
            "layanan",
            "contact",
        }
    ),
}

_GREETING_TERMS: frozenset[str] = frozenset(
    {"halo", "hallo", "hai", "hi", "hello", "pagi", "siang", "sore", "malam"}
)


@dataclass
class SemanticCacheHit:
    response: str
    intent: str
    similarity: float


@dataclass
class RetrievalCacheHit:
    context: str | None
    rows: list[tuple[int, str, str, float, str]]


@dataclass
class _ExactEntry:
    response: str
    intent: str
    expires_at: float


@dataclass
class _SemanticEntry:
    response: str
    intent: str
    embedding: list[float]
    expires_at: float


@dataclass
class _RetrievalEntry:
    context: str | None
    rows: list[tuple[int, str, str, float, str]]
    expires_at: float


class FastPathService:
    def __init__(
        self,
        *,
        router_min_confidence: float = 0.68,
        l1_ttl_seconds: int = 1800,
        l1_max_items: int = 512,
        l2_enabled: bool = True,
        l2_ttl_seconds: int = 3600,
        l2_max_items: int = 256,
        l2_min_similarity: float = 0.92,
        retrieval_ttl_seconds: int = 900,
        retrieval_max_items: int = 512,
    ) -> None:
        self.router_min_confidence = max(0.0, min(1.0, router_min_confidence))

        self._l1_ttl_seconds = max(10, int(l1_ttl_seconds))
        self._l1_max_items = max(8, int(l1_max_items))
        self._l1_cache: OrderedDict[str, _ExactEntry] = OrderedDict()

        self._l2_enabled = bool(l2_enabled)
        self._l2_ttl_seconds = max(10, int(l2_ttl_seconds))
        self._l2_max_items = max(8, int(l2_max_items))
        self._l2_min_similarity = max(0.0, min(1.0, float(l2_min_similarity)))
        self._l2_cache: OrderedDict[str, _SemanticEntry] = OrderedDict()

        self._retrieval_ttl_seconds = max(5, int(retrieval_ttl_seconds))
        self._retrieval_max_items = max(8, int(retrieval_max_items))
        self._retrieval_cache: OrderedDict[str, _RetrievalEntry] = OrderedDict()

        self._metrics: dict[str, int] = {
            "l1_hit": 0,
            "l1_miss": 0,
            "l2_hit": 0,
            "l2_miss": 0,
            "retrieval_hit": 0,
            "retrieval_miss": 0,
        }

    @staticmethod
    def normalize(text: str) -> str:
        lowered = (text or "").lower().strip()
        for source, target in _PHRASE_NORMALIZATION:
            lowered = lowered.replace(source, target)
        lowered = re.sub(r"[^\w\s]", " ", lowered)
        lowered = re.sub(r"\s+", " ", lowered).strip()
        if not lowered:
            return ""
        tokens = [token for token in lowered.split(" ") if token and token not in _STOP_WORDS]
        return " ".join(tokens) if tokens else lowered

    def route_intent(self, text: str) -> tuple[str, float]:
        normalized = self.normalize(text)
        tokens = set(normalized.split())
        if not tokens:
            return "fallback_rag", 0.0

        if tokens.issubset(_GREETING_TERMS) and len(tokens) <= 4:
            return "smalltalk", 0.95

        best_route = "fallback_rag"
        best_hits = 0
        for route, hints in _ROUTE_HINTS.items():
            hits = len(tokens.intersection(hints))
            if hits > best_hits:
                best_hits = hits
                best_route = route

        if best_hits <= 0:
            return "fallback_rag", 0.45
        if best_hits == 1:
            return best_route, 0.62
        if best_hits == 2:
            return best_route, 0.78
        return best_route, 0.9

    def get_l1(self, key: str) -> tuple[str, str] | None:
        now = time.time()
        entry = self._l1_cache.get(key)
        if entry is None:
            self._metrics["l1_miss"] += 1
            return None
        if entry.expires_at <= now:
            self._l1_cache.pop(key, None)
            self._metrics["l1_miss"] += 1
            return None
        self._l1_cache.move_to_end(key)
        self._metrics["l1_hit"] += 1
        return entry.response, entry.intent

    def set_l1(self, key: str, response: str, intent: str) -> None:
        if not key:
            return
        expires_at = time.time() + self._l1_ttl_seconds
        self._l1_cache[key] = _ExactEntry(response=response, intent=intent, expires_at=expires_at)
        self._l1_cache.move_to_end(key)
        while len(self._l1_cache) > self._l1_max_items:
            self._l1_cache.popitem(last=False)

    def get_l2(self, query_embedding: list[float]) -> SemanticCacheHit | None:
        if not self._l2_enabled or not query_embedding:
            return None

        now = time.time()
        best_key: str | None = None
        best_similarity = -1.0
        best_entry: _SemanticEntry | None = None

        for key, entry in list(self._l2_cache.items()):
            if entry.expires_at <= now:
                self._l2_cache.pop(key, None)
                continue
            similarity = self._cosine_similarity(query_embedding, entry.embedding)
            if similarity >= self._l2_min_similarity and similarity > best_similarity:
                best_key = key
                best_similarity = similarity
                best_entry = entry

        if best_key is None or best_entry is None:
            self._metrics["l2_miss"] += 1
            return None

        self._l2_cache.move_to_end(best_key)
        self._metrics["l2_hit"] += 1
        return SemanticCacheHit(
            response=best_entry.response,
            intent=best_entry.intent,
            similarity=best_similarity,
        )

    def set_l2(self, key: str, response: str, intent: str, embedding: list[float]) -> None:
        if not self._l2_enabled or not key or not embedding:
            return
        expires_at = time.time() + self._l2_ttl_seconds
        self._l2_cache[key] = _SemanticEntry(
            response=response,
            intent=intent,
            embedding=embedding,
            expires_at=expires_at,
        )
        self._l2_cache.move_to_end(key)
        while len(self._l2_cache) > self._l2_max_items:
            self._l2_cache.popitem(last=False)

    def get_retrieval(self, key: str) -> RetrievalCacheHit | None:
        now = time.time()
        entry = self._retrieval_cache.get(key)
        if entry is None:
            self._metrics["retrieval_miss"] += 1
            return None
        if entry.expires_at <= now:
            self._retrieval_cache.pop(key, None)
            self._metrics["retrieval_miss"] += 1
            return None
        self._retrieval_cache.move_to_end(key)
        self._metrics["retrieval_hit"] += 1
        return RetrievalCacheHit(context=entry.context, rows=entry.rows)

    def set_retrieval(
        self,
        key: str,
        context: str | None,
        rows: list[tuple[int, str, str, float, str]],
    ) -> None:
        if not key:
            return
        expires_at = time.time() + self._retrieval_ttl_seconds
        self._retrieval_cache[key] = _RetrievalEntry(
            context=context,
            rows=list(rows),
            expires_at=expires_at,
        )
        self._retrieval_cache.move_to_end(key)
        while len(self._retrieval_cache) > self._retrieval_max_items:
            self._retrieval_cache.popitem(last=False)

    def clear_retrieval_cache(self) -> None:
        self._retrieval_cache.clear()

    def clear_all(self) -> None:
        self._l1_cache.clear()
        self._l2_cache.clear()
        self._retrieval_cache.clear()

    def metrics_snapshot(self) -> dict[str, int]:
        return dict(self._metrics)

    def stats_snapshot(self) -> dict[str, float | int | bool]:
        metrics = self.metrics_snapshot()
        l1_total = metrics["l1_hit"] + metrics["l1_miss"]
        l2_total = metrics["l2_hit"] + metrics["l2_miss"]
        retrieval_total = metrics["retrieval_hit"] + metrics["retrieval_miss"]

        return {
            "router_min_confidence": self.router_min_confidence,
            "l1_enabled": True,
            "l1_size": len(self._l1_cache),
            "l1_max_items": self._l1_max_items,
            "l1_hit": metrics["l1_hit"],
            "l1_miss": metrics["l1_miss"],
            "l1_hit_rate": (metrics["l1_hit"] / l1_total) if l1_total else 0.0,
            "l2_enabled": self._l2_enabled,
            "l2_size": len(self._l2_cache),
            "l2_max_items": self._l2_max_items,
            "l2_hit": metrics["l2_hit"],
            "l2_miss": metrics["l2_miss"],
            "l2_hit_rate": (metrics["l2_hit"] / l2_total) if l2_total else 0.0,
            "l2_min_similarity": self._l2_min_similarity,
            "retrieval_cache_size": len(self._retrieval_cache),
            "retrieval_cache_max_items": self._retrieval_max_items,
            "retrieval_hit": metrics["retrieval_hit"],
            "retrieval_miss": metrics["retrieval_miss"],
            "retrieval_hit_rate": (metrics["retrieval_hit"] / retrieval_total) if retrieval_total else 0.0,
        }

    @staticmethod
    def _cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
        if not vec_a or not vec_b or len(vec_a) != len(vec_b):
            return 0.0
        dot = sum(left * right for left, right in zip(vec_a, vec_b))
        norm_a = math.sqrt(sum(value * value for value in vec_a))
        norm_b = math.sqrt(sum(value * value for value in vec_b))
        if norm_a <= 1e-9 or norm_b <= 1e-9:
            return 0.0
        return dot / (norm_a * norm_b)
