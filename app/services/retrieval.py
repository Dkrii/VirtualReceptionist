from __future__ import annotations

import asyncio
import hashlib
import logging
import re
import time
from typing import Any, Callable

from app.config import Settings
from app.services.cache import RedisCacheService
from app.services.db import DatabaseService
from app.services.embedding import OllamaEmbeddingService
from app.services.fast_path import FastPathService
from app.services.knowledge import KnowledgeBaseService


class KnowledgeRetrievalService:
    REWRITE_ENTITY_BLACKLIST = {
        "tamu",
        "visitor",
        "perusahaan",
        "company",
        "kantor",
        "pt",
        "abi",
    }

    def __init__(
        self,
        *,
        settings: Settings,
        knowledge: KnowledgeBaseService,
        embedding: OllamaEmbeddingService,
        db: DatabaseService,
        cache: RedisCacheService,
        fast_path: FastPathService,
        is_followup_query: Callable[[str], bool],
        logger: logging.Logger | None = None,
        observer=None,
    ) -> None:
        self.settings = settings
        self.knowledge = knowledge
        self.embedding = embedding
        self.db = db
        self.cache = cache
        self.fast_path = fast_path
        self.is_followup_query = is_followup_query
        self.logger = logger or logging.getLogger(__name__)
        self.observer = observer

    async def clear_search_cache(self) -> None:
        try:
            await self.cache.flush_pattern("knowledge:search:*")
        except Exception:
            pass

    async def search(self, query: str, top_k: int = 3) -> list[tuple[int, str, str, float, str]]:
        original_query = (query or "").strip()
        if not original_query:
            return []
        query = self._rewrite_query_for_retrieval(original_query)
        mode = (self.settings.knowledge_retrieval_mode or "hybrid").strip().lower()
        bounded_top_k = max(1, top_k)
        search_limit = max(
            bounded_top_k,
            min(8, max(3, int(self.settings.knowledge_vector_top_k))),
        )
        cache_key = self._build_search_cache_key(query, bounded_top_k, mode)
        try:
            cached_rows = self._deserialize_retrieval_rows(await self.cache.get(cache_key))
        except Exception:
            cached_rows = []
        if cached_rows:
            return cached_rows[:bounded_top_k]

        bm25_rows: list[tuple[int, str, str, float]] = []
        if mode in {"bm25", "hybrid", "vector"}:
            bm25_rows = self.knowledge.search_chunks(query, top_k=search_limit)
            if not bm25_rows and query != original_query:
                bm25_rows = self.knowledge.search_chunks(original_query, top_k=search_limit)

        vector_rows: list[tuple[int, str, str, float]] = []
        if mode in {"vector", "hybrid"} and self.settings.embedding_enabled:
            try:
                query_vector = await asyncio.wait_for(
                    self.embedding.embed_text(query),
                    timeout=min(4.0, float(self.settings.embedding_timeout_seconds)),
                )
                if query_vector:
                    vector_rows = await asyncio.wait_for(
                        self.db.search_chunks_by_embedding(query_vector, top_k=search_limit),
                        timeout=3.0,
                    )
                    min_similarity = float(self.settings.knowledge_vector_min_similarity)
                    vector_rows = [row for row in vector_rows if float(row[3]) >= min_similarity]
            except Exception as exc:
                self.logger.warning("vector_retrieval_failed detail=%s", exc)

        results: list[tuple[int, str, str, float, str]] = []
        if mode == "hybrid":
            if bm25_rows and vector_rows:
                hybrid_rows = self.knowledge.hybrid_search(
                    bm25_results=bm25_rows,
                    vector_results=vector_rows,
                    top_k=bounded_top_k,
                )
                results = [
                    (chunk_id, doc_name, content, float(score), method)
                    for chunk_id, doc_name, content, score, method in hybrid_rows
                ]
            elif vector_rows:
                results = [(r[0], r[1], r[2], float(r[3]), "vector") for r in vector_rows[:bounded_top_k]]
            else:
                results = [(r[0], r[1], r[2], float(r[3]), "bm25") for r in bm25_rows[:bounded_top_k]]
        elif mode == "vector":
            if vector_rows:
                results = [(r[0], r[1], r[2], float(r[3]), "vector") for r in vector_rows[:bounded_top_k]]
            elif bm25_rows:
                results = [(r[0], r[1], r[2], float(r[3]), "bm25") for r in bm25_rows[:bounded_top_k]]
        else:
            results = [(r[0], r[1], r[2], float(r[3]), "bm25") for r in bm25_rows[:bounded_top_k]]

        if results:
            try:
                await self.cache.set(
                    cache_key,
                    self._serialize_retrieval_rows(results),
                    ttl=max(60, min(900, int(self.settings.redis_default_ttl_seconds))),
                )
            except Exception:
                pass
        return results

    async def build_context(
        self,
        session_id: str,
        user_text: str,
    ) -> tuple[str | None, list[tuple[int, str, str, float, str]]]:
        started_at = time.perf_counter()
        context_max_chunks = max(1, min(3, int(getattr(self.settings, "knowledge_context_max_chunks", 3))))
        retrieval_limit = max(context_max_chunks, min(6, int(self.settings.knowledge_vector_top_k)))
        normalized_query = self.fast_path.normalize(user_text)
        if self.settings.fastpath_enabled and normalized_query:
            retrieval_cached = self.fast_path.get_retrieval(normalized_query)
            if retrieval_cached is not None:
                self.logger.info(
                    "rag_retrieval session_id=%s method=%s hits=%s",
                    session_id,
                    "cache",
                    len(retrieval_cached.rows),
                )
                if retrieval_cached.context:
                    self.logger.info("rag_context session_id=%s chars=%s", session_id, len(retrieval_cached.context))
                if self.observer is not None:
                    self.observer.record_retrieval(
                        session_id=session_id,
                        method="cache",
                        hits=len(retrieval_cached.rows),
                        top_score=float(retrieval_cached.rows[0][3]) if retrieval_cached.rows else None,
                        latency_ms=(time.perf_counter() - started_at) * 1000.0,
                        detail=f"query={normalized_query[:120]}",
                    )
                return retrieval_cached.context, retrieval_cached.rows

        retrieval_rows = await self.search(user_text, top_k=retrieval_limit)
        if retrieval_rows:
            top_score = float(retrieval_rows[0][3])
            method = retrieval_rows[0][4]
            self.logger.info(
                "rag_retrieval session_id=%s method=%s hits=%s top_score=%.4f",
                session_id,
                method,
                len(retrieval_rows),
                top_score,
            )
            lines = ["[Dari knowledge base]"]
            for _, doc_name, content, score, source in retrieval_rows[:context_max_chunks]:
                snippet = content.strip()
                if len(snippet) > 550:
                    snippet = snippet[:550].rstrip() + " ..."
                lines.append(f"- [{doc_name}] ({source}:{score:.4f}) {snippet}")
            context = "\n".join(lines)
            self.logger.info("rag_context session_id=%s chars=%s", session_id, len(context))
            if self.observer is not None:
                self.observer.record_retrieval(
                    session_id=session_id,
                    method=method,
                    hits=len(retrieval_rows),
                    top_score=top_score,
                    latency_ms=(time.perf_counter() - started_at) * 1000.0,
                    detail=f"query={normalized_query[:120] or user_text[:120]}",
                )
            if self.settings.fastpath_enabled and normalized_query:
                self.fast_path.set_retrieval(
                    key=normalized_query,
                    context=context,
                    rows=retrieval_rows,
                )
            return context, retrieval_rows

        fallback_ctx = self.knowledge.build_context(
            user_text,
            min_confidence=float(self.settings.knowledge_context_confidence_threshold),
            include_chunks=True,
        )
        if fallback_ctx:
            self.logger.info("rag_retrieval session_id=%s method=%s hits=%s", session_id, "bm25_fallback", 1)
            self.logger.info("rag_context session_id=%s chars=%s", session_id, len(fallback_ctx))
        else:
            self.logger.info("rag_retrieval session_id=%s method=%s hits=0", session_id, "none")
        if self.observer is not None:
            self.observer.record_retrieval(
                session_id=session_id,
                method="bm25_fallback" if fallback_ctx else "none",
                hits=1 if fallback_ctx else 0,
                latency_ms=(time.perf_counter() - started_at) * 1000.0,
                detail=f"query={normalized_query[:120] or user_text[:120]}",
            )
        if self.settings.fastpath_enabled and normalized_query:
            self.fast_path.set_retrieval(
                key=normalized_query,
                context=fallback_ctx,
                rows=retrieval_rows,
            )
        return fallback_ctx, retrieval_rows

    def _rewrite_query_for_retrieval(self, query_text: str) -> str:
        cleaned = (query_text or "").strip()
        if not cleaned:
            return cleaned
        if self.knowledge.has_entity_hint(cleaned):
            return cleaned
        if not self.is_followup_query(cleaned):
            return cleaned

        candidate_rows = self.knowledge.search_chunks(cleaned, top_k=1)
        if not candidate_rows:
            return cleaned

        candidate_content = str(candidate_rows[0][2] or "")
        inferred_entity = self.knowledge.extract_primary_entity(candidate_content)
        if not inferred_entity:
            return cleaned

        entity = inferred_entity.strip().lower()
        if not entity or entity in self.REWRITE_ENTITY_BLACKLIST:
            return cleaned

        return f"{entity} {cleaned}".strip()

    def _build_search_cache_key(self, query_text: str, top_k: int, mode: str) -> str:
        normalized = self.fast_path.normalize(query_text) or re.sub(r"\s+", " ", query_text.lower()).strip()
        payload = f"{mode}:{top_k}:{normalized}"
        digest = hashlib.sha1(payload.encode("utf-8")).hexdigest()
        return f"knowledge:search:{digest}"

    @staticmethod
    def _serialize_retrieval_rows(
        rows: list[tuple[int, str, str, float, str]],
    ) -> list[dict[str, object]]:
        return [
            {
                "chunk_id": int(chunk_id),
                "doc_name": str(doc_name),
                "content": str(content),
                "score": float(score),
                "method": str(method),
            }
            for chunk_id, doc_name, content, score, method in rows
        ]

    @staticmethod
    def _deserialize_retrieval_rows(payload: Any) -> list[tuple[int, str, str, float, str]]:
        if not isinstance(payload, list):
            return []
        rows: list[tuple[int, str, str, float, str]] = []
        for item in payload:
            if isinstance(item, dict):
                try:
                    rows.append(
                        (
                            int(item.get("chunk_id", 0)),
                            str(item.get("doc_name", "")),
                            str(item.get("content", "")),
                            float(item.get("score", 0.0)),
                            str(item.get("method", "bm25")),
                        )
                    )
                except (TypeError, ValueError):
                    continue
                continue
            if isinstance(item, (list, tuple)) and len(item) >= 5:
                try:
                    rows.append(
                        (
                            int(item[0]),
                            str(item[1]),
                            str(item[2]),
                            float(item[3]),
                            str(item[4]),
                        )
                    )
                except (TypeError, ValueError):
                    continue
        return rows
