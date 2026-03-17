from __future__ import annotations

import asyncio
import logging
import re
import shutil
import time
from datetime import datetime, timedelta
from pathlib import Path

from app.config import Settings
from app.models import (
    AdminSettingsOut,
    AdminSettingsUpdate,
    BootResponse,
    CameraPresenceResponse,
    ControlActionOut,
    ConversationReply,
    DashboardOverviewOut,
    DashboardTrendPoint,
    EmployeeOut,
    FaceDetectResponse,
    FaceModelStatusOut,
    FaceProfileOut,
    FaceRecognitionStatus,
    FaceRegisterResponse,
    FaceSampleOut,
    HealthReport,
    IntentOutput,
    IntentType,
    KioskState,
    ProximityDetectResponse,
    Role,
    ServiceStatusOut,
    ServiceStatusPanelOut,
    SessionSummary,
    SystemStatus,
    VisitRequestOut,
    VisitorLogListOut,
    VisitorLogOut,
)
from app.services.db import DatabaseService, InMemoryDatabaseService, PostgresDatabaseService, utc_now
from app.services.embedding import OllamaEmbeddingService
from app.services.face import FaceRecognitionService
from app.services.fast_path import FastPathService
from app.services.guardrail import SafetyGuard
from app.services.knowledge import KnowledgeBaseService
from app.services.live_search import LiveSearchService
from app.services.llm import OllamaLLMService
from app.services.stt import WhisperSTTService
from app.services.tts import TTSService
from app.services.wa import WhatsAppService
from app.state_machine import KioskStateMachine

logger = logging.getLogger(__name__)


class VirtualReceptionistOrchestrator:
    GUEST_GREETING_TEXT = "Selamat datang di PT AKEBONO BRAKE ASTRA INDONESIA. Ada yang bisa saya bantu?"
    RECOGNIZED_GREETING_TEMPLATE = "Selamat {time_of_day} {name}. Ada yang bisa saya bantu hari ini?"
    QUERY_FILLER_WORDS = {
        "permisi",
        "tolong",
        "mohon",
        "ya",
        "dong",
        "sih",
        "nih",
        "deh",
        "please",
    }
    QUERY_STOPWORDS = {
        "yang",
        "dan",
        "atau",
        "untuk",
        "dengan",
        "pada",
        "ada",
        "tolong",
        "jelaskan",
        "apakah",
        "berapa",
        "dimana",
        "mana",
        "kapan",
        "bagaimana",
    }
    FOLLOWUP_MARKERS = {
        "disebelah mana",
        "di sebelah mana",
        "sebelah mana",
        "yang dekat",
        "yang di",
        "yang lantai",
        "yang sebelah",
        "itu dimana",
        "lokasinya",
        "posisinya",
        "arahnya",
        "dekat lift",
        "dekat pintu",
    }
    LOCATION_HINTS = {
        "lantai",
        "lobi",
        "lobby",
        "dekat",
        "sisi",
        "sebelah",
        "blok",
        "gedung",
        "sayap",
        "area",
    }
    COMPANY_INTENTS = {
        "facility_location",
        "employee_search",
        "department_location",
        "meeting_room",
        "operational_hours",
        "location",
        "facility",
        "hours",
        "profile",
        "visit",
        "contact",
        "safety",
        "products",
    }

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.state_machine = KioskStateMachine()
        self.db: DatabaseService = self._build_database_service(settings)
        self.face = FaceRecognitionService(
            camera_required=settings.camera_required,
            registry_dir=settings.face_registry_dir,
            lbph_distance_max=settings.face_lbph_distance_max,
            backend_preference=settings.face_backend,
            min_profile_samples=settings.face_min_profile_samples,
            quality_min_face_ratio=settings.face_quality_min_box_ratio,
            quality_min_brightness=settings.face_quality_min_brightness,
            quality_max_brightness=settings.face_quality_max_brightness,
            quality_blur_threshold=settings.face_quality_blur_threshold,
        )
        self._face_registry_root = Path(settings.face_registry_dir).resolve()
        self.knowledge = KnowledgeBaseService(
            company_name=settings.company_name,
            bm25_min_score=settings.knowledge_bm25_min_score,
        )
        self.fast_path = FastPathService(
            router_min_confidence=settings.fastpath_router_min_confidence,
            l1_ttl_seconds=settings.fastpath_l1_ttl_seconds,
            l1_max_items=settings.fastpath_l1_max_items,
            l2_enabled=settings.fastpath_l2_enabled,
            l2_ttl_seconds=settings.fastpath_l2_ttl_seconds,
            l2_max_items=settings.fastpath_l2_max_items,
            l2_min_similarity=settings.fastpath_l2_min_similarity,
            retrieval_ttl_seconds=settings.fastpath_retrieval_cache_ttl_seconds,
            retrieval_max_items=settings.fastpath_retrieval_cache_max_items,
        )
        self.stt = WhisperSTTService(model_name=settings.whisper_model)
        self.llm = OllamaLLMService(
            base_url=settings.ollama_base_url,
            model=settings.ollama_model,
            timeout_seconds=settings.ollama_timeout_seconds,
            max_tokens=settings.llm_max_tokens,
            temperature=settings.llm_temperature,
            num_ctx=settings.llm_num_ctx,
        )
        self.embedding = OllamaEmbeddingService(
            base_url=settings.ollama_base_url,
            model=settings.embedding_model,
            enabled=settings.embedding_enabled,
            timeout_seconds=settings.embedding_timeout_seconds,
        )
        self.tts = TTSService()
        self.guardrail = SafetyGuard(enabled=settings.guardrail_enabled)

        self.live_search = LiveSearchService(
            enabled=settings.live_search_enabled,
            max_results=settings.live_search_max_results,
            timeout_seconds=settings.live_search_timeout_seconds,
        )
        self.wa = WhatsAppService(
            service_url=settings.whatsapp_service_url,
            required=settings.whatsapp_required,
            deferred_enabled=settings.whatsapp_deferred_enabled,
        )

        self.fallback_mode = False
        self.active_session_id: str | None = None
        self._busy_sessions: set[str] = set()
        self._reset_epoch: int = 0                # increments on force_reset to invalidate in-flight work
        self._watchdog_task: asyncio.Task | None = None  # [L2] idle-timeout background task
        self._last_greeting_at = None
        self._service_status_cache: ServiceStatusPanelOut | None = None
        self._service_status_cached_at: float = 0.0
        self._service_status_cache_ttl_seconds: float = 3.0
        self._dashboard_overview_cache: DashboardOverviewOut | None = None
        self._dashboard_overview_cached_at: float = 0.0
        self._dashboard_overview_cache_ttl_seconds: float = 8.0
        self._face_reload_task: asyncio.Task | None = None
        self._embedding_backfill_task: asyncio.Task | None = None
        self.face_recognition_enabled: bool = bool(settings.face_recognition_enabled)
        self.greeting_guest_template: str = (settings.greeting_guest_template or self.GUEST_GREETING_TEXT).strip()
        self.greeting_recognized_template: str = (
            settings.greeting_recognized_template or self.RECOGNIZED_GREETING_TEMPLATE
        ).strip()
        self.system_language: str = (settings.system_language or "id-ID").strip()
        self._visit_flows: dict[str, dict[str, str | None]] = {}
        self._session_contexts: dict[str, dict[str, str]] = {}

    def _is_greeting_locked(self) -> bool:
        if self._last_greeting_at is None:
            return False
        elapsed = utc_now() - self._last_greeting_at
        return elapsed.total_seconds() < self.settings.face_greeting_cooldown_seconds

    def _build_guest_greeting(self) -> str:
        greeting = (self.greeting_guest_template or self.GUEST_GREETING_TEXT).strip()
        return greeting or self.GUEST_GREETING_TEXT

    @staticmethod
    def _time_of_day() -> str:
        """Return Indonesian time-of-day salutation based on WIB (UTC+7) local hour."""
        import datetime as _dt
        wib = _dt.timezone(_dt.timedelta(hours=7))
        hour = _dt.datetime.now(wib).hour
        if 5 <= hour < 11:
            return "pagi"
        if 11 <= hour < 15:
            return "siang"
        if 15 <= hour < 18:
            return "sore"
        return "malam"

    def _build_recognized_greeting(self, visitor_name: str) -> str:
        display_name = self._format_recognized_name(visitor_name)
        time_of_day = self._time_of_day()
        template = self.greeting_recognized_template or self.RECOGNIZED_GREETING_TEMPLATE
        try:
            greeting = template.format(name=display_name, time_of_day=time_of_day)
        except Exception:
            greeting = self.RECOGNIZED_GREETING_TEMPLATE.format(name=display_name, time_of_day=time_of_day)
        return greeting.strip()

    def _preprocess_query(self, text: str) -> str:
        lowered = (text or "").lower().strip()
        if not lowered:
            return ""
        lowered = re.sub(r"[^\w\s]", " ", lowered)
        lowered = re.sub(r"\s+", " ", lowered).strip()
        tokens = [token for token in lowered.split(" ") if token and token not in self.QUERY_FILLER_WORDS]
        normalized = " ".join(tokens).strip()
        return normalized or lowered

    @classmethod
    def _query_keywords(cls, text: str) -> set[str]:
        cleaned = re.sub(r"[^\w\s]", " ", (text or "").lower())
        tokens = [tok.strip() for tok in cleaned.split() if tok.strip()]
        result: set[str] = set()
        for token in tokens:
            if len(token) <= 2:
                continue
            if token in cls.QUERY_FILLER_WORDS or token in cls.QUERY_STOPWORDS:
                continue
            result.add(token)
        return result

    def _get_session_context(self, session_id: str) -> dict[str, str]:
        ctx = self._session_contexts.get(session_id)
        if ctx is None:
            ctx = {}
            self._session_contexts[session_id] = ctx
        return ctx

    def _clear_session_context(self, session_id: str) -> None:
        self._session_contexts.pop(session_id, None)

    def _is_followup_query(self, text: str) -> bool:
        lowered = (text or "").lower().strip()
        if not lowered:
            return False
        if any(marker in lowered for marker in self.FOLLOWUP_MARKERS):
            return True
        tokens = lowered.split()
        if len(tokens) <= 3 and any(tok in self.LOCATION_HINTS for tok in tokens):
            return True
        return False

    def _has_location_hint(self, text: str) -> bool:
        lowered = (text or "").lower()
        if re.search(r"lantai\s*\d+", lowered):
            return True
        return any(f" {hint} " in f" {lowered} " for hint in self.LOCATION_HINTS)

    def _extract_location_from_text(self, text: str) -> str | None:
        lowered = (text or "").lower()
        if not lowered:
            return None
        match = re.search(r"lantai\s*\d+[a-z]?", lowered)
        if match:
            return match.group(0).strip()
        match = re.search(r"lobi\s+[a-z0-9]+", lowered)
        if match:
            return match.group(0).strip()
        match = re.search(r"(?:di|dekat|sisi|area)\s+([^\.,;\n]{3,60})", lowered)
        if match:
            candidate = match.group(1).strip()
            candidate = re.sub(r"\b(utama|terdekat|saja)\b", "", candidate).strip()
            return candidate or None
        return None

    def _resolve_query_with_context(self, session_id: str, query_text: str) -> str:
        cleaned = (query_text or "").strip()
        if not cleaned:
            return cleaned
        context = self._get_session_context(session_id)
        has_entity = self.knowledge.has_entity_hint(cleaned)
        if not has_entity and self._is_followup_query(cleaned):
            entity = context.get("entity")
            if entity:
                resolved = entity
                if context.get("location") and not self._has_location_hint(cleaned):
                    resolved = f"{resolved} di {context['location']}"
                return f"{resolved} {cleaned}".strip()
        return cleaned

    def _update_session_context(self, session_id: str, query_text: str, response_text: str | None = None) -> None:
        context = self._get_session_context(session_id)
        entity = self.knowledge.extract_primary_entity(query_text)
        if entity:
            context["entity"] = entity
        location_from_query = self._extract_location_from_text(query_text)
        if location_from_query:
            context["location"] = location_from_query
        if response_text:
            location_from_response = self._extract_location_from_text(response_text)
            if location_from_response:
                context["location"] = location_from_response

    def _is_retrieval_relevant(
        self,
        user_text: str,
        row: tuple[int, str, str, float, str],
    ) -> bool:
        _, _, content, score, source = row
        score_value = float(score)
        source_name = str(source).lower().strip()

        if source_name == "vector":
            min_score = max(float(self.settings.knowledge_vector_min_similarity), 0.42)
            if score_value < min_score:
                return False
        else:
            min_bm25 = max(float(self.settings.knowledge_bm25_min_score) * 0.75, 1.4)
            if score_value < min_bm25:
                return False

        query_keywords = self._query_keywords(user_text)
        if not query_keywords:
            return True
        content_keywords = self._query_keywords(content)
        overlap = query_keywords.intersection(content_keywords)
        if not overlap:
            return False
        if len(query_keywords) >= 3 and (len(overlap) / len(query_keywords)) < 0.2:
            return False
        return True

    def _trigger_tts_background(self, session_id: str, text: str) -> None:
        async def _run() -> None:
            try:
                await self.tts.speak(session_id, text)
            except Exception as exc:
                logger.warning("tts_background_failed session_id=%s detail=%s", session_id, exc)

        try:
            asyncio.create_task(_run())
        except Exception as exc:
            logger.warning("tts_background_schedule_failed session_id=%s detail=%s", session_id, exc)

    @staticmethod
    def _build_database_service(settings: Settings) -> DatabaseService:
        backend = settings.database_backend.lower()
        if backend in {"postgresql", "postgres"}:
            return PostgresDatabaseService(
                configured_database_url=settings.get_database_url(),
                safe_database_url=settings.get_safe_database_url(),
                connect_timeout_seconds=settings.database_connect_timeout_seconds,
                pool_min_size=settings.database_pool_min_size,
                pool_max_size=settings.database_pool_max_size,
                auto_init_schema=settings.database_auto_init_schema,
            )
        return InMemoryDatabaseService(
            configured_database_url=settings.get_database_url(),
            safe_database_url=settings.get_safe_database_url(),
        )

    async def boot(self) -> BootResponse:
        try:
            await self.db.init()
        except Exception:
            # Health report below will expose actual DB error detail.
            pass
        # Load document chunks and build BM25 index
        await self._reload_knowledge_chunks()
        await self._reload_face_model()
        if self._embedding_backfill_task is None or self._embedding_backfill_task.done():
            self._embedding_backfill_task = asyncio.create_task(self._backfill_missing_embeddings())
        reports = await self.run_health_checks()
        critical_failed = any(report.critical and not report.ok for report in reports)

        self.fallback_mode = critical_failed
        if not critical_failed:

            # Pre-load model before first interaction to avoid cold-start timeout race.
            # Keep it bounded so boot doesn't hang forever on a slow machine.
            try:
                await asyncio.wait_for(self.llm.warmup(), timeout=25.0)
            except Exception:
                # If bounded warmup misses the window, continue startup.
                # generate() has cold-timeout + retry fallback protection.
                pass

            # Preload XTTS model once to avoid first-request latency spikes.
            try:
                await asyncio.wait_for(self.tts.warmup(), timeout=45.0)
            except Exception:
                pass
            # Start session watchdog only once
            if self._watchdog_task is None or self._watchdog_task.done():
                self._watchdog_task = asyncio.create_task(self._session_watchdog())

        if not critical_failed:
            if self.state_machine.state == KioskState.BOOTING:
                self.state_machine.transition(KioskState.IDLE)
                message = "System ready. Entering idle mode."
            elif self.state_machine.state == KioskState.SESSION_END:
                self.state_machine.transition(KioskState.IDLE)
                message = "System recovered. Entering idle mode."
            elif self.state_machine.state == KioskState.IDLE:
                message = "System already in idle mode."
            else:
                message = f"System healthy while active in {self.state_machine.state}."
        else:
            message = "Critical service failure. Show fallback screen."

        return BootResponse(
            state=self.state_machine.state,
            fallback_mode=self.fallback_mode,
            services=reports,
            message=message,
        )

    async def shutdown(self) -> None:
        if self._embedding_backfill_task is not None:
            self._embedding_backfill_task.cancel()
            self._embedding_backfill_task = None
        if self._watchdog_task is not None:
            self._watchdog_task.cancel()
            self._watchdog_task = None
        self.face.shutdown()
        await self.db.close()

    async def reload_knowledge_chunks(self) -> int:
        """Public method: reload BM25 index from DB. Call after upload/delete."""
        return await self._reload_knowledge_chunks()

    async def _reload_knowledge_chunks(self) -> int:
        try:
            chunks = await self.db.get_all_chunks()
            self.knowledge.load_chunks(chunks)
            self.fast_path.clear_retrieval_cache()
            return len(chunks)
        except Exception:
            # DB may not be ready yet; ignore â€” chunks will stay empty
            return 0

    async def index_document_embeddings(self, doc_id: int, batch_limit: int = 200) -> int:
        if not self.settings.embedding_enabled:
            return 0
        rows = await self.db.list_chunks_without_embeddings(doc_id=doc_id, limit=max(1, batch_limit))
        if not rows:
            return 0

        stored = 0
        for chunk_id, _, content, _ in rows:
            try:
                vector = await self.embedding.embed_text(content)
            except Exception as exc:
                logger.warning("embedding_failed chunk_id=%s detail=%s", chunk_id, exc)
                continue
            if not vector:
                continue
            await self.db.update_chunk_embedding(chunk_id, vector)
            stored += 1

        if stored > 0:
            logger.info("embedding_indexed doc_id=%s stored=%s", doc_id, stored)
        return stored

    async def _backfill_missing_embeddings(self, batch_limit: int = 300) -> None:
        if not self.settings.embedding_enabled:
            return
        rows = await self.db.list_chunks_without_embeddings(doc_id=None, limit=max(1, batch_limit))
        if not rows:
            return

        indexed = 0
        for chunk_id, _, content, _ in rows:
            try:
                vector = await self.embedding.embed_text(content)
            except Exception as exc:
                logger.warning("embedding_backfill_failed chunk_id=%s detail=%s", chunk_id, exc)
                continue
            if not vector:
                continue
            await self.db.update_chunk_embedding(chunk_id, vector)
            indexed += 1

        if indexed > 0:
            logger.info("embedding_backfill_done indexed=%s", indexed)

    async def search_knowledge(self, query: str, top_k: int = 3) -> list[tuple[int, str, str, float, str]]:
        mode = (self.settings.knowledge_retrieval_mode or "hybrid").strip().lower()
        bounded_top_k = max(1, top_k)

        # Fast path: BM25 is CPU-local and much faster than remote embedding calls.
        # Use BM25 first for hybrid mode and short user queries.
        if mode in {"bm25", "hybrid"}:
            bm25_rows = self.knowledge.search_chunks(query, top_k=bounded_top_k)
            if bm25_rows:
                return [(r[0], r[1], r[2], float(r[3]), "bm25") for r in bm25_rows]

        if mode in {"vector", "hybrid"} and self.settings.embedding_enabled:
            try:
                query_vector = await asyncio.wait_for(
                    self.embedding.embed_text(query),
                    timeout=min(4.0, float(self.settings.embedding_timeout_seconds)),
                )
                if query_vector:
                    vector_rows = await asyncio.wait_for(
                        self.db.search_chunks_by_embedding(query_vector, top_k=bounded_top_k),
                        timeout=3.0,
                    )
                    min_similarity = float(self.settings.knowledge_vector_min_similarity)
                    vector_rows = [row for row in vector_rows if float(row[3]) >= min_similarity]
                    if vector_rows:
                        return [(r[0], r[1], r[2], float(r[3]), "vector") for r in vector_rows]
            except Exception as exc:
                logger.warning("vector_retrieval_failed detail=%s", exc)

        bm25_rows = self.knowledge.search_chunks(query, top_k=bounded_top_k)
        return [(r[0], r[1], r[2], float(r[3]), "bm25") for r in bm25_rows]

    async def build_knowledge_context(
        self,
        session_id: str,
        user_text: str,
    ) -> tuple[str | None, list[tuple[int, str, str, float, str]]]:
        normalized_query = self.fast_path.normalize(user_text)
        if self.settings.fastpath_enabled and normalized_query:
            retrieval_cached = self.fast_path.get_retrieval(normalized_query)
            if retrieval_cached is not None:
                logger.info(
                    "rag_retrieval session_id=%s method=%s hits=%s",
                    session_id,
                    "cache",
                    len(retrieval_cached.rows),
                )
                if retrieval_cached.context:
                    logger.info("rag_context session_id=%s chars=%s", session_id, len(retrieval_cached.context))
                return retrieval_cached.context, retrieval_cached.rows

        retrieval_rows = await self.search_knowledge(user_text, top_k=self.settings.knowledge_vector_top_k)
        if retrieval_rows:
            top_score = float(retrieval_rows[0][3])
            method = retrieval_rows[0][4]
            logger.info(
                "rag_retrieval session_id=%s method=%s hits=%s top_score=%.4f",
                session_id,
                method,
                len(retrieval_rows),
                top_score,
            )
            lines = ["[Dari knowledge base]"]
            for _, doc_name, content, score, source in retrieval_rows[:3]:
                snippet = content.strip()
                if len(snippet) > 550:
                    snippet = snippet[:550].rstrip() + " ..."
                lines.append(f"- [{doc_name}] ({source}:{score:.4f}) {snippet}")
            context = "\n".join(lines)
            logger.info("rag_context session_id=%s chars=%s", session_id, len(context))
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
            logger.info("rag_retrieval session_id=%s method=%s hits=%s", session_id, "bm25_fallback", 1)
            logger.info("rag_context session_id=%s chars=%s", session_id, len(fallback_ctx))
        else:
            logger.info("rag_retrieval session_id=%s method=%s hits=0", session_id, "none")
        if self.settings.fastpath_enabled and normalized_query:
            self.fast_path.set_retrieval(
                key=normalized_query,
                context=fallback_ctx,
                rows=retrieval_rows,
            )
        return fallback_ctx, retrieval_rows

    def _build_grounded_answer_from_rows(
        self,
        user_text: str,
        retrieval_rows: list[tuple[int, str, str, float, str]],
    ) -> str | None:
        if not retrieval_rows:
            return None
        top_content = str(retrieval_rows[0][2] or "").strip()
        if not top_content:
            return None

        query_keywords = self._query_keywords(user_text)

        qa_pairs = re.findall(
            r"Tanya:\s*(.*?)\s*Jawab:\s*(.*?)(?=\n\s*Tanya:|\Z)",
            top_content,
            flags=re.IGNORECASE | re.DOTALL,
        )
        if qa_pairs:
            ranked_pairs: list[tuple[float, str]] = []
            for q, a in qa_pairs:
                question = re.sub(r"\s+", " ", (q or "").strip())
                answer = re.sub(r"\s+", " ", (a or "").strip())
                if not answer:
                    continue
                if query_keywords:
                    q_overlap = len(query_keywords.intersection(self._query_keywords(question)))
                    a_overlap = len(query_keywords.intersection(self._query_keywords(answer)))
                    score = float((q_overlap * 2) + a_overlap)
                    if score <= 0:
                        continue
                else:
                    score = 1.0
                ranked_pairs.append((score, answer))
            if ranked_pairs:
                ranked_pairs.sort(key=lambda item: item[0], reverse=True)
                best = self._clean_grounded_sentence(ranked_pairs[0][1])
                if best:
                    return (best[:260].rstrip() + " ...") if len(best) > 260 else best

        sentences = [
            self._clean_grounded_sentence(re.sub(r"\s+", " ", chunk).strip())
            for chunk in re.split(r"(?<=[.!?])\s+|\n+", top_content)
            if chunk and chunk.strip()
        ]
        sentences = [sentence for sentence in sentences if sentence]
        if not sentences:
            return None

        ranked: list[tuple[float, str]] = []
        for sentence in sentences:
            if sentence.strip().endswith("?"):
                continue
            sentence_keywords = self._query_keywords(sentence)
            overlap = len(query_keywords.intersection(sentence_keywords)) if query_keywords else 0
            if query_keywords and overlap == 0:
                continue
            score = float(overlap)
            score -= min(0.8, max(0, len(sentence) - 200) / 220)
            ranked.append((score, sentence))

        if not ranked:
            condensed = re.sub(r"\s+", " ", top_content).strip()
            condensed = self._clean_grounded_sentence(condensed)
            return (condensed[:220].rstrip() + " ...") if len(condensed) > 220 else condensed

        ranked.sort(key=lambda item: item[0], reverse=True)
        selected: list[str] = []
        total_chars = 0
        for _, sentence in ranked[:3]:
            if sentence in selected:
                continue
            next_len = total_chars + len(sentence) + (1 if selected else 0)
            if selected and next_len > 260:
                continue
            selected.append(sentence)
            total_chars = next_len
            if len(selected) >= 2:
                break

        answer = " ".join(selected).strip() if selected else ""
        if not answer:
            return None
        return (answer[:260].rstrip() + " ...") if len(answer) > 260 else answer

    @staticmethod
    def _clean_grounded_sentence(text: str) -> str:
        cleaned = re.sub(r"\s+", " ", (text or "").strip())
        cleaned = re.sub(r"^FAQ\s+[^-\n]+-\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"^Tanya:\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"^Jawab:\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"^[=\-]{3,}\s*", "", cleaned)
        if "?" in cleaned:
            _, right = cleaned.split("?", 1)
            if right.strip():
                cleaned = right.strip()
        return cleaned.strip(" -")

    async def _reload_face_model(self) -> int:
        try:
            profiles = await self.db.list_face_profiles()
            samples = await self.db.list_face_samples()
            sample_count = await asyncio.to_thread(
                self.face.train_from_registry,
                profiles,
                samples,
            )
            logger.info("face_model_reload samples=%s profiles=%s", sample_count, len(profiles))
            return sample_count
        except Exception as exc:
            logger.warning("face_model_reload_failed detail=%s", exc)
            return 0

    async def _reload_face_model_background(self) -> None:
        try:
            await self._reload_face_model()
        finally:
            self._face_reload_task = None

    def _queue_face_model_reload(self) -> None:
        if self._face_reload_task is not None and not self._face_reload_task.done():
            return
        self._face_reload_task = asyncio.create_task(self._reload_face_model_background())

    @staticmethod
    def _to_face_profile_out(row: dict) -> FaceProfileOut:
        return FaceProfileOut(
            profile_id=str(row["profile_id"]),
            display_name=str(row["display_name"]),
            is_active=bool(row.get("is_active", True)),
            sample_count=int(row.get("sample_count", 0)),
            created_at=str(row.get("created_at", "")),
            updated_at=str(row.get("updated_at", "")),
            preview_image_path=str(row.get("preview_image_path", "")) or None,
        )

    @staticmethod
    def _sanitize_profile_slug(display_name: str) -> str:
        lowered = display_name.strip().lower()
        normalized = re.sub(r"[^a-z0-9]+", "-", lowered).strip("-")
        return normalized or "visitor"

    async def list_face_profiles(self) -> list[FaceProfileOut]:
        rows = await self.db.list_face_profiles()
        sample_rows = await self.db.list_face_samples()
        preview_by_profile: dict[str, str] = {}
        for sample in sample_rows:
            profile_id = str(sample.get("profile_id", ""))
            if not profile_id or profile_id in preview_by_profile:
                continue
            preview_by_profile[profile_id] = str(sample.get("file_path", ""))
        for row in rows:
            pid = str(row.get("profile_id", ""))
            if pid in preview_by_profile:
                row["preview_image_path"] = preview_by_profile[pid]
        return [self._to_face_profile_out(row) for row in rows]

    async def rename_face_profile(self, profile_id: str, display_name: str) -> FaceProfileOut:
        cleaned = display_name.strip()
        if len(cleaned) < 2:
            raise ValueError("display_name minimal 2 karakter")
        row = await self.db.update_face_profile_name(profile_id=profile_id, display_name=cleaned)
        sample_rows = await self.db.list_face_samples(profile_id=profile_id)
        if sample_rows:
            row["preview_image_path"] = str(sample_rows[0].get("file_path", ""))
        self._queue_face_model_reload()
        return self._to_face_profile_out(row)

    async def register_face_profile(
        self,
        display_name: str,
        uploads: list[tuple[str, bytes]],
    ) -> FaceRegisterResponse:
        cleaned_name = display_name.strip()
        if len(cleaned_name) < 2:
            raise ValueError("display_name minimal 2 karakter")
        if len(uploads) < 1 or len(uploads) > 30:
            raise ValueError("jumlah foto harus 1 sampai 30 file")

        base_slug = self._sanitize_profile_slug(cleaned_name)
        profile_id = f"{base_slug}-{str(time.time_ns())[-8:]}"
        await self.db.add_face_profile(
            profile_id=profile_id,
            display_name=cleaned_name,
            is_active=True,
        )

        try:
            prepared = self.face.prepare_face_samples(profile_id=profile_id, image_files=uploads)
        except Exception as exc:
            await self.db.delete_face_profile(profile_id)
            profile_dir = self._face_registry_root / profile_id
            if profile_dir.exists():
                shutil.rmtree(profile_dir, ignore_errors=True)
            raise ValueError(str(exc)) from exc
        existing_hashes: set[str] = set()
        stored_rows: list[dict] = []
        duplicate_count = 0
        for item in prepared:
            if item.image_sha256 in existing_hashes:
                duplicate_count += 1
                duplicate_path = Path(item.file_path)
                if not duplicate_path.is_absolute():
                    duplicate_path = (Path.cwd() / duplicate_path).resolve()
                if duplicate_path.exists():
                    duplicate_path.unlink(missing_ok=True)
                continue
            existing_hashes.add(item.image_sha256)
            try:
                row = await self.db.add_face_sample(
                    sample_id=item.sample_id,
                    profile_id=profile_id,
                    file_path=item.file_path,
                    image_sha256=item.image_sha256,
                )
                stored_rows.append(row)
            except Exception:
                duplicate_count += 1
                sample_path = Path(item.file_path)
                if not sample_path.is_absolute():
                    sample_path = (Path.cwd() / sample_path).resolve()
                if sample_path.exists():
                    sample_path.unlink(missing_ok=True)

        if not stored_rows:
            await self.db.delete_face_profile(profile_id)
            profile_dir = self._face_registry_root / profile_id
            if profile_dir.exists():
                shutil.rmtree(profile_dir, ignore_errors=True)
            raise ValueError("tidak ada sample valid tersimpan")

        self._queue_face_model_reload()

        profile_rows = await self.db.list_face_profiles()
        profile_row = next(
            (row for row in profile_rows if str(row.get("profile_id")) == profile_id),
            None,
        )
        if profile_row is None:
            raise ValueError("gagal memuat profil wajah setelah registrasi")

        samples_out = [
            FaceSampleOut(
                sample_id=str(row["sample_id"]),
                profile_id=str(row["profile_id"]),
                file_path=str(row["file_path"]),
                created_at=str(row["created_at"]),
            )
            for row in stored_rows
        ]
        return FaceRegisterResponse(
            profile=self._to_face_profile_out(profile_row),
            samples=samples_out,
            total_uploaded=len(uploads),
            stored_samples=len(stored_rows),
            duplicate_samples=duplicate_count,
            message="Face profile berhasil diregistrasi. Model wajah diperbarui di background.",
        )

    async def delete_face_profile(self, profile_id: str) -> None:
        await self.db.delete_face_profile(profile_id)
        profile_dir = self._face_registry_root / profile_id
        if profile_dir.exists():
            shutil.rmtree(profile_dir, ignore_errors=True)
        self._queue_face_model_reload()

    async def get_face_model_status(self) -> FaceModelStatusOut:
        status = self.face.get_model_status()
        profile_count = int(status["profile_count"])
        model_loaded = bool(status["model_loaded"])
        active_backend = str(status.get("active_backend", "lbph"))
        vector_count = int(status.get("training_vector_count", 0))
        insufficient_profile_count = int(status.get("insufficient_profile_count", 0))
        min_profile_samples = int(status.get("min_profile_samples", 1))
        if not model_loaded:
            msg = "Model belum dilatih. Daftarkan wajah lalu klik Re-train."
        elif profile_count == 0:
            msg = "Tidak ada profil aktif dalam model."
        else:
            msg = f"Model aktif ({active_backend}): {profile_count} profil, ~{vector_count} vektor latih."
        if insufficient_profile_count > 0:
            msg += (
                f" {insufficient_profile_count} profil diabaikan"
                f" (sample < {min_profile_samples})."
            )
        if self._face_reload_task is not None and not self._face_reload_task.done():
            msg += " Sinkronisasi model sedang berjalan di background."
        return FaceModelStatusOut(
            model_loaded=model_loaded,
            profile_count=profile_count,
            training_vector_count=vector_count,
            recognition_enabled=self.face_recognition_enabled,
            message=msg,
        )

    async def retrain_face_model(self) -> FaceModelStatusOut:
        await self._reload_face_model()
        return await self.get_face_model_status()

    async def run_health_checks(self, per_check_timeout_seconds: float | None = None) -> list[HealthReport]:
        async def _run_with_timeout(check_coro, service_name: str) -> tuple[bool, str]:
            if per_check_timeout_seconds is None:
                return await check_coro
            try:
                return await asyncio.wait_for(check_coro, timeout=per_check_timeout_seconds)
            except TimeoutError:
                return False, f"{service_name} health check timeout ({per_check_timeout_seconds:.1f}s)"
            except Exception as exc:
                return False, f"{service_name} health check error: {exc}"

        checks = await asyncio.gather(
            _run_with_timeout(self.face.health_check(), "camera"),
            _run_with_timeout(self.face.engine_health_check(), "face_recognition"),
            _run_with_timeout(self._microphone_check(), "microphone"),
            _run_with_timeout(self.knowledge.health_check(), "knowledge_base"),
            _run_with_timeout(self.stt.health_check(), "whisper"),
            _run_with_timeout(self.llm.health_check(), "ollama"),
            _run_with_timeout(self.embedding.health_check(), "embedding"),
            _run_with_timeout(self.db.embedding_health_check(), "vector_db"),
            _run_with_timeout(self.tts.health_check(), "tts"),
            _run_with_timeout(self.db.health_check(), "database"),
            _run_with_timeout(self.wa.health_check(), "whatsapp"),
            _run_with_timeout(self.live_search.health_check(), "live_search"),
        )

        return [
            HealthReport(
                service="camera",
                ok=checks[0][0],
                detail=checks[0][1],
                critical=self.settings.camera_required,
            ),
            HealthReport(
                service="face_recognition",
                ok=checks[1][0],
                detail=checks[1][1],
                critical=self.face_recognition_enabled,
            ),
            HealthReport(
                service="microphone",
                ok=checks[2][0],
                detail=checks[2][1],
                critical=self.settings.microphone_required,
            ),
            HealthReport(
                service="knowledge_base",
                ok=checks[3][0],
                detail=checks[3][1],
                critical=False,
            ),
            HealthReport(
                service="whisper",
                ok=checks[4][0],
                detail=checks[4][1],
                critical=True,
            ),
            HealthReport(
                service="ollama",
                ok=checks[5][0],
                detail=checks[5][1],
                critical=False,
            ),
            HealthReport(
                service="embedding",
                ok=checks[6][0],
                detail=checks[6][1],
                critical=False,
            ),
            HealthReport(
                service="vector_db",
                ok=checks[7][0],
                detail=checks[7][1],
                critical=False,
            ),
            HealthReport(
                service="tts",
                ok=checks[8][0],
                detail=checks[8][1],
                critical=True,
            ),
            HealthReport(
                service="database",
                ok=checks[9][0],
                detail=checks[9][1],
                critical=self.settings.database_required,
            ),
            HealthReport(
                service="whatsapp",
                ok=checks[10][0],
                detail=checks[10][1],
                critical=self.settings.whatsapp_required,
            ),
            HealthReport(
                service="live_search",
                ok=checks[11][0],
                detail=checks[11][1],
                critical=False,
            ),
        ]

    async def detect_face(
        self,
        known_face_id: str | None = None,
        frame_count: int | None = None,
    ) -> FaceDetectResponse:
        if self.state_machine.state not in {KioskState.IDLE, KioskState.PROXIMITY_DETECTED}:
            raise ValueError(f"Cannot detect face from state {self.state_machine.state}")

        requested_frames = frame_count or self.settings.face_scan_frames
        scan_frames = max(1, min(requested_frames, 10))
        self.state_machine.transition(KioskState.FACE_SCANNING)

        recognized = False
        visitor_name = "Visitor"
        confidence: float | None = None
        recognition_status = FaceRecognitionStatus.UNKNOWN
        identify_started = time.perf_counter()
        if self.face_recognition_enabled:
            try:
                match_result = await self.face.identify_with_confidence(
                    known_face_id=known_face_id,
                    match_threshold=self.settings.face_match_threshold,
                    uncertain_threshold=self.settings.face_uncertain_threshold,
                    frame_count=scan_frames,
                )
                recognized = match_result.recognized
                visitor_name = match_result.visitor_name
                confidence = round(match_result.confidence, 3)
                recognition_status = FaceRecognitionStatus(match_result.status)
                normalized_name = visitor_name.strip().lower()
                has_named_candidate = normalized_name not in {"", "visitor", "guest", "tamu", "unknown"}
                if not recognized and recognition_status == FaceRecognitionStatus.UNCERTAIN and has_named_candidate:
                    recognized = True
                    recognition_status = FaceRecognitionStatus.RECOGNIZED
                elif not recognized and has_named_candidate:
                    model_status = self.face.get_model_status()
                    if int(model_status.get("profile_count", 0)) == 1:
                        recognized = True
                        recognition_status = FaceRecognitionStatus.RECOGNIZED
            except RuntimeError as exc:
                recognized = False
                visitor_name = "Visitor"
                recognition_status = FaceRecognitionStatus.UNKNOWN
                logger.warning("face_identify_failed detail=%s", exc)
        face_identify_ms = (time.perf_counter() - identify_started) * 1000
        logger.info(
            "face_identify_ms=%.1f recognized=%s status=%s confidence=%s",
            face_identify_ms,
            recognized,
            recognition_status.value,
            f"{confidence:.3f}" if confidence is not None else "None",
        )

        self.state_machine.transition(KioskState.GREETING)

        session = await self.db.create_session(visitor_name=visitor_name, recognized=recognized)
        self.active_session_id = session.session_id
        self._reset_visit_flow(session.session_id, visitor_name)

        if recognized:
            greeting = self._build_recognized_greeting(visitor_name)
        else:
            greeting = self._build_guest_greeting()

        await self.db.add_message(session.session_id, Role.ASSISTANT, greeting)
        try:
            tts_audio_path = await self.tts.speak(session.session_id, greeting)
        except Exception as exc:
            logger.warning("greeting_tts_failed session_id=%s detail=%s", session.session_id, exc)
            tts_audio_path = None
        self._last_greeting_at = utc_now()
        self.state_machine.transition(KioskState.CONVERSING)

        return FaceDetectResponse(
            session_id=session.session_id,
            recognized=recognized,
            visitor_name=visitor_name,
            recognition_status=recognition_status,
            confidence=confidence,
            greeting=greeting,
            tts_audio_path=tts_audio_path,
            state=self.state_machine.state,
        )

    async def detect_visitor_nearby(
        self,
        distance_m: float,
        threshold_m: float = 1.0,
        face_box_ratio: float | None = None,
        box_ratio_threshold: float | None = None,
        known_face_id: str | None = None,
        frame_count: int | None = None,
    ) -> ProximityDetectResponse:
        if threshold_m <= 0:
            raise ValueError("threshold_m must be greater than 0")
        if box_ratio_threshold is not None and box_ratio_threshold < 0:
            raise ValueError("box_ratio_threshold must be greater than or equal to 0")

        if self.state_machine.state != KioskState.IDLE:
            return ProximityDetectResponse(
                detected=False,
                within_range=False,
                distance_m=distance_m,
                threshold_m=threshold_m,
                session_started=False,
                message=f"System busy in state {self.state_machine.state}",
                face_result=None,
            )

        effective_box_threshold = (
            box_ratio_threshold
            if box_ratio_threshold is not None
            else self.settings.proximity_box_ratio_threshold
        )
        within_range_by_distance = distance_m <= threshold_m
        within_range_by_box = (
            face_box_ratio is not None and face_box_ratio >= effective_box_threshold
        )
        within_range = within_range_by_distance or within_range_by_box
        if not within_range:
            return ProximityDetectResponse(
                detected=False,
                within_range=False,
                distance_m=distance_m,
                threshold_m=threshold_m,
                session_started=False,
                message="No visitor in trigger distance",
                face_result=None,
            )

        if self._is_greeting_locked():
            return ProximityDetectResponse(
                detected=True,
                within_range=True,
                distance_m=distance_m,
                threshold_m=threshold_m,
                session_started=False,
                message="Greeting cooldown active",
                face_result=None,
            )

        self.state_machine.transition(KioskState.PROXIMITY_DETECTED)
        face_result = await self.detect_face(
            known_face_id=known_face_id,
            frame_count=frame_count,
        )
        return ProximityDetectResponse(
            detected=True,
            within_range=True,
            distance_m=distance_m,
            threshold_m=threshold_m,
            session_started=True,
            message="Visitor detected and auto-greeting triggered",
            face_result=face_result,
        )

    async def detect_visitor_nearby_auto(
        self,
        threshold_m: float = 1.0,
        box_ratio_threshold: float | None = None,
        sample_frames: int = 3,
        camera_index: int = 0,
        known_face_id: str | None = None,
        frame_count: int | None = None,
    ) -> ProximityDetectResponse:
        if self.state_machine.state != KioskState.IDLE:
            return ProximityDetectResponse(
                detected=False,
                within_range=False,
                distance_m=threshold_m + 1.0,
                threshold_m=threshold_m,
                session_started=False,
                message=f"System busy in state {self.state_machine.state}",
                face_result=None,
            )

        presence_started = time.perf_counter()
        try:
            face_box_ratio = self.face.estimate_face_box_ratio(
                sample_frames=sample_frames,
                camera_index=camera_index,
                warmup_frames=0,
            )
        except RuntimeError as exc:
            camera_presence_ms = (time.perf_counter() - presence_started) * 1000
            logger.warning(
                "camera_presence_ms=%.1f camera_presence_error=%s",
                camera_presence_ms,
                exc,
            )
            return ProximityDetectResponse(
                detected=False,
                within_range=False,
                distance_m=threshold_m + 1.0,
                threshold_m=threshold_m,
                session_started=False,
                message=f"Camera proximity detection failed: {exc}",
                face_result=None,
            )
        camera_presence_ms = (time.perf_counter() - presence_started) * 1000
        logger.info("camera_presence_ms=%.1f face_box_ratio=%s", camera_presence_ms, face_box_ratio)

        if face_box_ratio is None:
            return ProximityDetectResponse(
                detected=False,
                within_range=False,
                distance_m=threshold_m + 1.0,
                threshold_m=threshold_m,
                session_started=False,
                message="No face detected in sampled frames",
                face_result=None,
            )

        # Unknown true distance; pass a far distance and rely on face_box_ratio proxy.
        return await self.detect_visitor_nearby(
            distance_m=threshold_m + 1.0,
            threshold_m=threshold_m,
            face_box_ratio=face_box_ratio,
            box_ratio_threshold=box_ratio_threshold,
            known_face_id=known_face_id,
            frame_count=frame_count,
        )

    async def check_camera_presence(
        self,
        box_ratio_threshold: float | None = None,
        sample_frames: int = 3,
        camera_index: int = 0,
    ) -> CameraPresenceResponse:
        if sample_frames <= 0:
            raise ValueError("sample_frames must be greater than 0")
        effective_threshold = (
            box_ratio_threshold
            if box_ratio_threshold is not None
            else self.settings.proximity_box_ratio_threshold
        )
        if effective_threshold < 0:
            raise ValueError("box_ratio_threshold must be greater than or equal to 0")

        try:
            face_box_ratio = self.face.estimate_face_box_ratio(
                sample_frames=sample_frames,
                camera_index=camera_index,
                warmup_frames=0,
            )
        except RuntimeError as exc:
            return CameraPresenceResponse(
                present=False,
                face_box_ratio=None,
                box_ratio_threshold=effective_threshold,
                message=f"Camera presence check failed: {exc}",
            )

        if face_box_ratio is None:
            return CameraPresenceResponse(
                present=False,
                face_box_ratio=None,
                box_ratio_threshold=effective_threshold,
                message="No face detected",
            )

        present = face_box_ratio >= effective_threshold
        return CameraPresenceResponse(
            present=present,
            face_box_ratio=face_box_ratio,
            box_ratio_threshold=effective_threshold,
            message="Face present" if present else "Face too far",
        )

    @staticmethod
    def _format_recognized_name(visitor_name: str) -> str:
        normalized = visitor_name.strip()
        lowered = normalized.lower()
        if lowered.startswith("bapak "):
            return "Pak " + normalized[6:].strip()
        return normalized

    async def start_manual_session(
        self, visitor_name: str = "Visitor", recognized: bool = False
    ) -> FaceDetectResponse:
        if self.state_machine.state != KioskState.IDLE:
            raise ValueError(f"Cannot start session from state {self.state_machine.state}")

        session = await self.db.create_session(visitor_name=visitor_name, recognized=recognized)
        self.active_session_id = session.session_id
        self._reset_visit_flow(session.session_id, visitor_name)
        self.state_machine.transition(KioskState.CONVERSING)

        greeting = self._build_recognized_greeting(visitor_name) if recognized else self._build_guest_greeting()
        await self.db.add_message(session.session_id, Role.ASSISTANT, greeting)
        try:
            tts_audio_path = await self.tts.speak(session.session_id, greeting)
        except Exception as exc:
            logger.warning("manual_session_tts_failed session_id=%s detail=%s", session.session_id, exc)
            tts_audio_path = None
        self._last_greeting_at = utc_now()

        return FaceDetectResponse(
            session_id=session.session_id,
            recognized=recognized,
            visitor_name=visitor_name,
            recognition_status=FaceRecognitionStatus.UNKNOWN,
            greeting=greeting,
            tts_audio_path=tts_audio_path,
            state=self.state_machine.state,
        )

    def _reset_visit_flow(self, session_id: str, visitor_name: str) -> None:
        self._visit_flows[session_id] = {
            "stage": "idle",
            "employee_name": None,
            "department": None,
            "appointment": None,
            "visitor_name": None if visitor_name.strip().lower() in {"visitor", "guest", "tamu", "unknown"} else visitor_name,
            "phone": None,
            "company": None,
            "purpose": None,
        }
        self._session_contexts[session_id] = {}

    def _get_visit_flow(self, session_id: str, visitor_name: str) -> dict[str, str | None]:
        if session_id not in self._visit_flows:
            self._reset_visit_flow(session_id, visitor_name)
        return self._visit_flows[session_id]

    def _clear_visit_flow(self, session_id: str) -> None:
        self._visit_flows.pop(session_id, None)

    @staticmethod
    def _is_yes_text(text: str) -> bool:
        lowered = text.lower().strip()
        yes_terms = {
            "ya", "iya", "y", "betul", "benar", "setuju", "yes", "ok", "oke", "sudah", "udah"
        }
        return lowered in yes_terms or any(
            marker in lowered for marker in ("ya benar", "iya benar", "betul", "benar")
        )

    @staticmethod
    def _is_no_text(text: str) -> bool:
        lowered = text.lower().strip()
        no_terms = {
            "tidak", "enggak", "nggak", "ga", "gak", "bukan", "belum", "no", "tidak ada"
        }
        return lowered in no_terms or any(marker in lowered for marker in ("tidak", "belum", "bukan"))

    @staticmethod
    def _extract_department(text: str) -> str | None:
        match = re.search(
            r"(?:bagian|departemen|divisi)\s+([a-zA-Z0-9&\-/\s]{2,40})",
            text,
            re.IGNORECASE,
        )
        if not match:
            match = re.search(
                r"\bdari\s+([a-zA-Z0-9&\-/\s]{2,24})$",
                text.strip(),
                re.IGNORECASE,
            )
        if not match:
            return None
        department = re.sub(r"\s+", " ", match.group(1)).strip(" .,:;")
        if department.lower() in {"sana", "sini", "situ", "lobby"}:
            return None
        if not department:
            return None
        compact = department.replace(" ", "")
        if compact.isalpha() and len(compact) <= 3:
            return department.upper()
        return department.title()

    def _extract_visitor_data(self, text: str) -> dict[str, str]:
        lowered = text.lower()
        parsed: dict[str, str] = {}

        if "nama" in lowered:
            match = re.search(r"nama\s*[:\-]\s*(.+)", text, re.IGNORECASE)
            if match:
                parsed["visitor_name"] = match.group(1).strip()

        if any(k in lowered for k in ("nomor", "telepon", "hp", "whatsapp", "wa")):
            match = re.search(
                r"(?:nomor\s*(?:telepon|hp)?|no\.?\s*(?:telepon|hp)?|whatsapp|wa)\s*[:\-]\s*([+\d][\d\s\-]{7,20})",
                text,
                re.IGNORECASE,
            )
            if match:
                parsed["phone"] = re.sub(r"\s+", "", match.group(1).strip())

        if any(k in lowered for k in ("perusahaan", "instansi")):
            match = re.search(r"(?:perusahaan|instansi)\s*[:\-]\s*(.+)", text, re.IGNORECASE)
            if match:
                parsed["company"] = match.group(1).strip()

        if any(k in lowered for k in ("keperluan", "tujuan")):
            match = re.search(r"(?:keperluan|tujuan)\s*[:\-]\s*(.+)", text, re.IGNORECASE)
            if match:
                parsed["purpose"] = match.group(1).strip()

        if len(parsed) < 3:
            parts = [p.strip() for p in re.split(r"[\n,;]+", text) if p.strip()]
            if len(parts) >= 4 and "visitor_name" not in parsed and "phone" not in parsed:
                parsed.setdefault("visitor_name", parts[0])
                maybe_phone = re.sub(r"\s+", "", parts[1])
                if re.search(r"\d{8,}", maybe_phone):
                    parsed.setdefault("phone", maybe_phone)
                    parsed.setdefault("company", parts[2])
                    parsed.setdefault("purpose", ", ".join(parts[3:]))

        cleaned: dict[str, str] = {}
        for key, value in parsed.items():
            compact = value.strip()
            if compact:
                cleaned[key] = compact
        return cleaned

    @staticmethod
    def _normalize_person_name(name: str) -> str:
        normalized = (name or "").strip().lower()
        normalized = re.sub(r"^(bapak|pak|ibu|bu|mas|mbak)\s+", "", normalized)
        normalized = re.sub(r"[^a-z0-9\s]", " ", normalized)
        normalized = re.sub(r"\s+", " ", normalized).strip()
        return normalized

    @staticmethod
    def _extract_plain_employee_hint(text: str) -> str | None:
        patterns = (
            r"(?:bertemu|ketemu|temui|hubungi|panggil)\s+([a-zA-Z][a-zA-Z\s]{1,40})",
            r"(?:dengan|sama)\s+([a-zA-Z][a-zA-Z\s]{1,40})",
        )
        for pattern in patterns:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                candidate = re.sub(r"\s+", " ", match.group(1)).strip(" .,:;")
                candidate = re.sub(
                    r"\b(dari|bagian|departemen|divisi)\b.*$",
                    "",
                    candidate,
                    flags=re.IGNORECASE,
                ).strip()
                if candidate and len(candidate) >= 2:
                    return candidate.title()
        return None

    async def _suggest_employee_from_directory(
        self,
        user_text: str,
        extracted_employee: str | None,
        department: str | None,
    ) -> tuple[str | None, str | None, list[str]]:
        employees = await self.db.list_employees(active_only=True)
        if not employees:
            return extracted_employee, department, []

        matched_department = department
        if department:
            dept_l = department.lower().strip()
            for item in employees:
                emp_dept = str(item.get("department", "")).strip()
                emp_dept_l = emp_dept.lower()
                if dept_l == emp_dept_l or dept_l in emp_dept_l or emp_dept_l in dept_l:
                    matched_department = emp_dept
                    break

        candidates = employees
        if matched_department:
            dept_l = matched_department.lower().strip()
            dept_filtered = [
                item for item in employees
                if dept_l in str(item.get("department", "")).lower()
                or str(item.get("department", "")).lower() in dept_l
            ]
            if dept_filtered:
                candidates = dept_filtered

        name_hint = extracted_employee or self._extract_plain_employee_hint(user_text)
        if not name_hint:
            if len(candidates) == 1:
                employee_name = str(candidates[0].get("display_name", "")).strip()
                if employee_name:
                    return employee_name, matched_department, []
            suggestions = [str(item.get("display_name", "")).strip() for item in candidates[:3] if str(item.get("display_name", "")).strip()]
            return extracted_employee, matched_department, suggestions

        name_hint_n = self._normalize_person_name(name_hint)
        if not name_hint_n:
            suggestions = [str(item.get("display_name", "")).strip() for item in candidates[:3] if str(item.get("display_name", "")).strip()]
            return extracted_employee, matched_department, suggestions

        best_name: str | None = None
        best_score = 0.0
        for item in candidates:
            display_name = str(item.get("display_name", "")).strip()
            normalized_display = self._normalize_person_name(display_name)
            if not normalized_display:
                continue
            score = 0.0
            if name_hint_n == normalized_display:
                score = 1.0
            elif name_hint_n in normalized_display or normalized_display in name_hint_n:
                score = 0.9
            else:
                hint_tokens = set(name_hint_n.split())
                disp_tokens = set(normalized_display.split())
                if hint_tokens and disp_tokens:
                    overlap = len(hint_tokens & disp_tokens)
                    if overlap > 0:
                        score = 0.65 + min(0.25, overlap * 0.1)
            if score > best_score:
                best_score = score
                best_name = display_name

        suggestions = [str(item.get("display_name", "")).strip() for item in candidates[:3] if str(item.get("display_name", "")).strip()]
        if best_name and best_score >= 0.65:
            return best_name, matched_department, suggestions
        return extracted_employee, matched_department, suggestions

    def _build_waiting_response(self, employee_name: str, department: str | None, status: str) -> str:
        dept_suffix = f" dari departemen {department}" if department else ""
        employee_ref = f"{employee_name}{dept_suffix}"

        if status == "sent":
            return (
                f"Permintaan kunjungan Anda telah berhasil kami catat dan sudah kami kirimkan kepada {employee_ref}.\n\n"
                "Informasi kedatangan Anda telah diteruskan agar beliau mengetahui bahwa Anda sedang menunggu di area lobby.\n\n"
                "Silakan menunggu dengan nyaman di area lobby.\n"
                f"{employee_name} akan segera menghubungi Anda melalui WhatsApp atau datang menemui Anda setelah menerima pemberitahuan ini.\n\n"
                "Terima kasih atas kesabaran Anda."
            )
        if status == "queued":
            return (
                f"Permintaan kunjungan Anda telah berhasil kami catat dan akan segera diteruskan kepada {employee_ref}.\n\n"
                "Informasi kedatangan Anda telah kami catat agar beliau mengetahui bahwa Anda sedang menunggu di area lobby.\n\n"
                "Silakan menunggu dengan nyaman di area lobby.\n\n"
                "Terima kasih atas kesabaran Anda."
            )
        return (
            f"Permintaan kunjungan Anda untuk bertemu {employee_ref} telah berhasil kami catat.\n\n"
            "Layanan notifikasi sedang tidak tersedia saat ini. Silakan menghubungi resepsionis agar dapat segera dibantu secara manual.\n\n"
            "Terima kasih atas kesabaran Anda."
        )

    def _build_whatsapp_message(
        self,
        employee_name: str,
        visitor_name: str,
        phone: str,
        company: str | None,
        purpose: str,
        appointment: str | None,
        department: str | None,
    ) -> str:
        appointment_line = "Sudah" if appointment == "yes" else "Belum"
        company_text = company or "-"
        return (
            f"Halo {employee_name},\n\n"
            f"Ada tamu yang ingin bertemu dengan Anda di lobby {self.settings.company_name}.\n\n"
            f"Nama Tamu : {visitor_name}\n"
            f"Nomor Telepon : {phone}\n"
            f"Perusahaan/Instansi : {company_text}\n"
            f"Keperluan : {purpose}\n"
            f"Status Janji : {appointment_line}\n"
            f"Departemen Tujuan : {department or '-'}\n\n"
            "Mohon dapat menghubungi tamu tersebut melalui WhatsApp atau menemui tamu di lobby apabila berkenan.\n\n"
            "Terima kasih."
        )

    async def _respond_and_speak(
        self,
        session_id: str,
        response: str,
        intent: IntentType,
        target_employee: str | None = None,
        action_status: str | None = None,
    ) -> ConversationReply:
        await self.db.add_message(session_id, Role.ASSISTANT, response)
        self._trigger_tts_background(session_id, response)
        return ConversationReply(
            session_id=session_id,
            response=response,
            intent=intent,
            target_employee=target_employee,
            action_status=action_status,
            tts_audio_path=None,
            state=self.state_machine.state,
        )

    async def _run_employee_visit_flow(
        self,
        session_id: str,
        user_text: str,
        session_visitor_name: str,
    ) -> ConversationReply | None:
        flow = self._get_visit_flow(session_id, session_visitor_name)
        stage = (flow.get("stage") or "idle").strip()
        employee = flow.get("employee_name")
        department = flow.get("department")

        if stage == "waiting_employee_response":
            lowered = user_text.lower().strip()
            if self._is_yes_text(user_text):
                flow["stage"] = "idle"
                return await self._respond_and_speak(
                    session_id=session_id,
                    response="Baik, silakan sampaikan kebutuhan Anda berikutnya.",
                    intent=IntentType.REQUEST_GENERAL_INFO,
                )
            if self._is_no_text(user_text) or self.llm._is_end_session_text(lowered):
                goodbye_text = (
                    "Baik, informasi kunjungan Anda sudah diteruskan ke karyawan yang dituju. "
                    "Silakan menunggu di area lobby. Terima kasih."
                )
                await self.db.add_message(session_id, Role.ASSISTANT, goodbye_text)
                _, goodbye, audio_path = await self.end_session(
                    session_id=session_id,
                    reason="user_requested",
                    goodbye_text=goodbye_text,
                )
                return ConversationReply(
                    session_id=session_id,
                    response=goodbye,
                    intent=IntentType.END_SESSION,
                    tts_audio_path=audio_path,
                    state=self.state_machine.state,
                )
            return await self._respond_and_speak(
                session_id=session_id,
                response=(
                    "Informasi kunjungan Anda sudah kami teruskan ke karyawan tujuan melalui WhatsApp. "
                    "Silakan menunggu di area lobby."
                ),
                intent=IntentType.REQUEST_GENERAL_INFO,
            )

        if stage == "offer_more_help":
            if self._is_no_text(user_text):
                goodbye_text = (
                    "Baik, terima kasih telah menggunakan layanan Virtual Receptionist PT Akebono Brake Astra Indonesia.\n\n"
                    "Semoga kunjungan Anda berjalan dengan lancar. Selamat menunggu di area lobby."
                )
                await self.db.add_message(session_id, Role.ASSISTANT, goodbye_text)
                _, goodbye, audio_path = await self.end_session(
                    session_id=session_id,
                    reason="user_requested",
                    goodbye_text=goodbye_text,
                )
                return ConversationReply(
                    session_id=session_id,
                    response=goodbye,
                    intent=IntentType.END_SESSION,
                    tts_audio_path=audio_path,
                    state=self.state_machine.state,
                )
            if self._is_yes_text(user_text):
                flow["stage"] = "idle"
                return await self._respond_and_speak(
                    session_id=session_id,
                    response="Baik, silakan sampaikan kebutuhan Anda berikutnya.",
                    intent=IntentType.REQUEST_GENERAL_INFO,
                )
            return await self._respond_and_speak(
                session_id=session_id,
                response="Apakah ada hal lain yang dapat saya bantu? Jika tidak ada, silakan jawab 'tidak'.",
                intent=IntentType.REQUEST_GENERAL_INFO,
            )

        contact_requested = self.llm._is_contact_request(user_text.lower())
        if stage == "idle" and not contact_requested:
            return None

        extracted_employee = self.llm._extract_employee_name(user_text)
        extracted_department = self._extract_department(user_text)
        if extracted_department:
            flow["department"] = extracted_department
        resolved_employee, resolved_department, suggestions = await self._suggest_employee_from_directory(
            user_text=user_text,
            extracted_employee=extracted_employee,
            department=flow.get("department"),
        )
        if resolved_department:
            flow["department"] = resolved_department

        if stage == "idle":
            if resolved_employee:
                flow["employee_name"] = resolved_employee
                flow["stage"] = "confirm_employee"
                response = (
                    f"Baik, Anda ingin bertemu dengan {resolved_employee}"
                    + (f" dari departemen {flow['department']}, apakah benar?" if flow.get("department") else ", apakah benar?")
                )
                return await self._respond_and_speak(
                    session_id=session_id,
                    response=response,
                    intent=IntentType.REQUEST_CONTACT_EMPLOYEE,
                    target_employee=resolved_employee,
                )

            flow["stage"] = "ask_employee_name"
            if flow.get("department"):
                if suggestions:
                    response = (
                        "Baik, apakah Anda mengetahui nama karyawan yang ingin Anda temui di departemen tersebut? "
                        f"Contoh yang tersedia: {', '.join(suggestions)}."
                    )
                else:
                    response = "Baik, apakah Anda mengetahui nama karyawan yang ingin Anda temui di departemen tersebut?"
            else:
                response = "Baik, silakan sebutkan nama karyawan atau departemen yang ingin Anda temui."
            return await self._respond_and_speak(
                session_id=session_id,
                response=response,
                intent=IntentType.REQUEST_CONTACT_EMPLOYEE,
            )

        if stage == "ask_employee_name":
            if resolved_employee:
                flow["employee_name"] = resolved_employee
                flow["stage"] = "confirm_employee"
                response = (
                    f"Baik, Anda ingin bertemu dengan {resolved_employee}"
                    + (f" dari departemen {flow['department']}, apakah benar?" if flow.get("department") else ", apakah benar?")
                )
                return await self._respond_and_speak(
                    session_id=session_id,
                    response=response,
                    intent=IntentType.REQUEST_CONTACT_EMPLOYEE,
                    target_employee=resolved_employee,
                )

            response = "Baik, mohon sebutkan nama karyawan yang ingin Anda temui agar saya bisa melanjutkan proses."
            if flow.get("department") and suggestions:
                response += f" Contoh yang tersedia: {', '.join(suggestions)}."
            return await self._respond_and_speak(
                session_id=session_id,
                response=response,
                intent=IntentType.REQUEST_CONTACT_EMPLOYEE,
            )

        if stage == "confirm_employee":
            if self._is_yes_text(user_text):
                flow["stage"] = "ask_appointment"
                return await self._respond_and_speak(
                    session_id=session_id,
                    response=f"Apakah Anda sudah memiliki janji sebelumnya dengan {employee or 'karyawan tersebut'}?",
                    intent=IntentType.REQUEST_CONTACT_EMPLOYEE,
                    target_employee=employee,
                )
            if self._is_no_text(user_text):
                flow["stage"] = "ask_employee_name"
                flow["employee_name"] = None
                return await self._respond_and_speak(
                    session_id=session_id,
                    response="Baik, silakan sebutkan kembali nama karyawan yang ingin Anda temui.",
                    intent=IntentType.REQUEST_CONTACT_EMPLOYEE,
                )
            return await self._respond_and_speak(
                session_id=session_id,
                response="Mohon konfirmasi dengan jawaban 'ya' atau 'tidak'.",
                intent=IntentType.REQUEST_CONTACT_EMPLOYEE,
                target_employee=employee,
            )

        if stage == "ask_appointment":
            lowered = user_text.lower().strip()
            if self._is_yes_text(user_text):
                flow["appointment"] = "yes"
            elif any(token in lowered for token in ("belum", "tidak", "enggak", "nggak", "ga")):
                flow["appointment"] = "no"
            else:
                return await self._respond_and_speak(
                    session_id=session_id,
                    response="Mohon jawab 'ya' jika sudah memiliki janji, atau 'belum' jika belum ada janji.",
                    intent=IntentType.REQUEST_CONTACT_EMPLOYEE,
                    target_employee=employee,
                )

            flow["stage"] = "collect_visitor_data"
            return await self._respond_and_speak(
                session_id=session_id,
                response=(
                    f"Baik, sebelum saya menghubungi {employee or 'karyawan tujuan'}, saya memerlukan beberapa informasi dari Anda.\n\n"
                    "Mohon mengisi data berikut:\n"
                    "â€¢ Nama Anda\n"
                    "â€¢ Nomor telepon\n"
                    "â€¢ Perusahaan atau instansi (jika ada)\n"
                    "â€¢ Tujuan atau keperluan bertemu"
                ),
                intent=IntentType.REQUEST_CONTACT_EMPLOYEE,
                target_employee=employee,
            )

        if stage == "collect_visitor_data":
            updates = self._extract_visitor_data(user_text)
            for key, value in updates.items():
                flow[key] = value

            missing_fields: list[str] = []
            if not flow.get("visitor_name"):
                missing_fields.append("Nama Anda")
            phone = flow.get("phone")
            if not phone or not re.search(r"\d{8,}", phone):
                missing_fields.append("Nomor telepon")
            if not flow.get("purpose"):
                missing_fields.append("Tujuan atau keperluan bertemu")

            if missing_fields:
                prompt = "Data belum lengkap. Mohon lengkapi:\n" + "\n".join(f"â€¢ {item}" for item in missing_fields)
                return await self._respond_and_speak(
                    session_id=session_id,
                    response=prompt,
                    intent=IntentType.REQUEST_CONTACT_EMPLOYEE,
                    target_employee=employee,
                )

            employee_name = flow.get("employee_name") or "pegawai terkait"
            visitor_name = flow.get("visitor_name") or session_visitor_name
            company = flow.get("company")
            purpose = flow.get("purpose") or "Konsultasi"
            appointment = flow.get("appointment")
            department = flow.get("department")

            if self.state_machine.state == KioskState.CONVERSING:
                self.state_machine.transition(KioskState.PROCESSING_ACTION)

            final_response, action_status = await self._handle_contact_employee(
                session_id=session_id,
                employee_name=employee_name,
                visitor_name=visitor_name,
                visitor_phone=flow.get("phone") or "-",
                visitor_company=company,
                visit_purpose=purpose,
                appointment_status=appointment,
                department=department,
            )
            if self.state_machine.state == KioskState.PROCESSING_ACTION:
                self.state_machine.transition(KioskState.CONVERSING)

            flow["stage"] = "waiting_employee_response"
            combined_response = final_response
            return await self._respond_and_speak(
                session_id=session_id,
                response=combined_response,
                intent=IntentType.REQUEST_CONTACT_EMPLOYEE,
                target_employee=employee_name,
                action_status=action_status,
            )

        return None

    async def process_conversation(self, session_id: str, raw_input: str) -> ConversationReply:
        reset_epoch_at_start = self._reset_epoch

        # Single DB call: validate session + check timeout
        session = await self._assert_and_validate(session_id)

        # Auto-recover: if session is valid but state machine fell back to IDLE (e.g. after
        # server reload without page refresh), silently re-enter CONVERSING.
        if self.state_machine.state == KioskState.IDLE:
            self.active_session_id = session_id
            self.state_machine.transition(KioskState.CONVERSING)

        if self.state_machine.state not in {KioskState.CONVERSING, KioskState.PROCESSING_ACTION}:
            raise ValueError(f"Cannot process conversation from state {self.state_machine.state}")

        if session_id in self._busy_sessions:
            raise ValueError("System sedang menjawab. Mohon tunggu sampai jawaban selesai.")

        self._busy_sessions.add(session_id)

        try:
            try:
                user_text = await self.stt.transcribe(raw_input)
            except ValueError:
                retry_text = "Maaf, suara kurang jelas. Bisa diulang lebih pelan?"
                await self.db.add_message(session_id, Role.ASSISTANT, retry_text)
                self._trigger_tts_background(session_id, retry_text)
                return ConversationReply(
                    session_id=session_id,
                    response=retry_text,
                    intent=IntentType.NONE,
                    tts_audio_path=None,
                    state=self.state_machine.state,
                )

            await self.db.add_message(session_id, Role.USER, user_text)
            query_text = self._preprocess_query(user_text)

            fastpath_enabled = bool(self.settings.fastpath_enabled)
            normalized_query = self.fast_path.normalize(query_text) if fastpath_enabled else ""
            routed_intent, routed_confidence = self.fast_path.route_intent(query_text) if fastpath_enabled else ("fallback_rag", 0.0)
            semantic_query_embedding: list[float] | None = None

            guardrail_hit = self.guardrail.check_input(user_text)
            if guardrail_hit is not None:
                return await self._respond_and_speak(
                    session_id=session_id,
                    response=guardrail_hit.response,
                    intent=IntentType.REQUEST_GENERAL_INFO,
                )

            guided_flow_reply = await self._run_employee_visit_flow(
                session_id=session_id,
                user_text=user_text,
                session_visitor_name=session.visitor_name,
            )
            if guided_flow_reply is not None:
                return guided_flow_reply

            deterministic_intent = self.llm._deterministic_intent(user_text)
            if (
                deterministic_intent is not None
                and deterministic_intent.intent == IntentType.REQUEST_CONTACT_EMPLOYEE
            ):
                await self.db.add_message(session_id, Role.ASSISTANT, deterministic_intent.response)
                self.state_machine.transition(KioskState.PROCESSING_ACTION)
                final_response, action_status = await self._handle_contact_employee(
                    session_id=session_id,
                    employee_name=deterministic_intent.target_employee or "pegawai terkait",
                    visitor_name=session.visitor_name,
                )
                await self.db.add_message(session_id, Role.ASSISTANT, final_response)
                self._trigger_tts_background(session_id, final_response)
                self.state_machine.transition(KioskState.CONVERSING)
                return ConversationReply(
                    session_id=session_id,
                    response=final_response,
                    intent=IntentType.REQUEST_CONTACT_EMPLOYEE,
                    target_employee=deterministic_intent.target_employee,
                    action_status=action_status,
                    tts_audio_path=None,
                    state=self.state_machine.state,
                )

            # â”€â”€ Summarize shortcut: user wants a shorter version of the last reply â”€â”€â”€â”€
            # Detected purely from the utterance â€” no LLM, no knowledge lookup needed.
            if self.llm._is_summarize_request(user_text):
                recent_msgs = await self.db.get_messages(session_id, limit=8)
                # Find the most recent non-trivial assistant reply (ignore short ack phrases)
                last_assistant = next(
                    (
                        m for m in reversed(recent_msgs)
                        if m.role == Role.ASSISTANT and len(m.content) > 40
                    ),
                    None,
                )
                if last_assistant:
                    summary = self.llm._deterministic_summarize(last_assistant.content)
                    await self.db.add_message(session_id, Role.ASSISTANT, summary)
                    self._trigger_tts_background(session_id, summary)
                    return ConversationReply(
                        session_id=session_id,
                        response=summary,
                        intent=IntentType.SUMMARIZE_LAST,
                        tts_audio_path=None,
                        state=self.state_machine.state,
                    )
                # No prior lengthy reply found â€” no-op, fall through to normal flow

            if (
                fastpath_enabled
                and normalized_query
                and routed_intent == "smalltalk"
                and routed_confidence >= self.fast_path.router_min_confidence
            ):
                greeting_response = "Halo, selamat datang. Ada yang bisa saya bantu?"
                logger.info(
                    "fastpath_hit session_id=%s layer=router route=%s confidence=%.2f",
                    session_id,
                    routed_intent,
                    routed_confidence,
                )
                return await self._respond_and_speak(
                    session_id=session_id,
                    response=greeting_response,
                    intent=IntentType.REQUEST_GENERAL_INFO,
                )

            if fastpath_enabled and normalized_query:
                l1_hit = self.fast_path.get_l1(normalized_query)
                if l1_hit is not None:
                    cached_response, cached_intent_raw = l1_hit
                    try:
                        cached_intent = IntentType(cached_intent_raw)
                    except ValueError:
                        cached_intent = IntentType.REQUEST_GENERAL_INFO
                    logger.info(
                        "fastpath_hit session_id=%s layer=l1 route=%s confidence=%.2f",
                        session_id,
                        routed_intent,
                        routed_confidence,
                    )
                    return await self._respond_and_speak(
                        session_id=session_id,
                        response=cached_response,
                        intent=cached_intent,
                    )

                if self.settings.fastpath_l2_enabled and self.settings.embedding_enabled:
                    try:
                        semantic_query_embedding = await self.embedding.embed_text(normalized_query)
                    except Exception as exc:
                        logger.warning("fastpath_l2_embed_failed session_id=%s detail=%s", session_id, exc)
                        semantic_query_embedding = None

                    if semantic_query_embedding:
                        l2_hit = self.fast_path.get_l2(semantic_query_embedding)
                        if l2_hit is not None:
                            try:
                                semantic_intent = IntentType(l2_hit.intent)
                            except ValueError:
                                semantic_intent = IntentType.REQUEST_GENERAL_INFO
                            logger.info(
                                "fastpath_hit session_id=%s layer=l2 similarity=%.4f",
                                session_id,
                                l2_hit.similarity,
                            )
                            return await self._respond_and_speak(
                                session_id=session_id,
                                response=l2_hit.response,
                                intent=semantic_intent,
                            )

            # Knowledge can be disabled via config while keeping data intact.
            knowledge_enabled = self.settings.knowledge_enabled
            llm_mode = (self.settings.llm_answer_mode or "auto").strip().lower()
            force_llm = llm_mode == "always"

            # Context resolver: enrich follow-up queries with last known entity/location.
            resolved_query = self._resolve_query_with_context(session_id, query_text)
            intent_name, intent_confidence = self.knowledge.detect_intent(resolved_query)
            is_company_intent = (
                intent_name in self.COMPANY_INTENTS
                and intent_confidence >= float(self.settings.knowledge_intent_confidence_threshold)
            )

            if is_company_intent and not force_llm:
                if not knowledge_enabled:
                    unknown_response = self.knowledge.unknown_info_response()
                    if fastpath_enabled and normalized_query:
                        self.fast_path.set_l1(
                            key=normalized_query,
                            response=unknown_response,
                            intent=IntentType.REQUEST_GENERAL_INFO.value,
                        )
                    self._update_session_context(session_id, resolved_query, unknown_response)
                    return await self._respond_and_speak(
                        session_id=session_id,
                        response=unknown_response,
                        intent=IntentType.REQUEST_GENERAL_INFO,
                    )

                knowledge_context, retrieval_rows = await self.build_knowledge_context(
                    session_id=session_id,
                    user_text=resolved_query,
                )
                if retrieval_rows and not self._is_retrieval_relevant(resolved_query, retrieval_rows[0]):
                    retrieval_rows = []
                    knowledge_context = None

                grounded_answer = self._build_grounded_answer_from_rows(resolved_query, retrieval_rows)
                if grounded_answer:
                    if fastpath_enabled and normalized_query:
                        self.fast_path.set_l1(
                            key=normalized_query,
                            response=grounded_answer,
                            intent=IntentType.REQUEST_GENERAL_INFO.value,
                        )
                        if self.settings.fastpath_l2_enabled and self.settings.embedding_enabled:
                            if semantic_query_embedding is None:
                                try:
                                    semantic_query_embedding = await self.embedding.embed_text(normalized_query)
                                except Exception:
                                    semantic_query_embedding = None
                            if semantic_query_embedding:
                                self.fast_path.set_l2(
                                    key=normalized_query,
                                    response=grounded_answer,
                                    intent=IntentType.REQUEST_GENERAL_INFO.value,
                                    embedding=semantic_query_embedding,
                                )
                    self._update_session_context(session_id, resolved_query, grounded_answer)
                    return await self._respond_and_speak(
                        session_id=session_id,
                        response=grounded_answer,
                        intent=IntentType.REQUEST_GENERAL_INFO,
                    )

                unknown_response = self.knowledge.unknown_info_response()
                if fastpath_enabled and normalized_query:
                    self.fast_path.set_l1(
                        key=normalized_query,
                        response=unknown_response,
                        intent=IntentType.REQUEST_GENERAL_INFO.value,
                    )
                self._update_session_context(session_id, resolved_query, unknown_response)
                return await self._respond_and_speak(
                    session_id=session_id,
                    response=unknown_response,
                    intent=IntentType.REQUEST_GENERAL_INFO,
                )
            # Keep short history for conversational continuity.
            can_skip_history = False
            history_limit = max(3, min(5, int(getattr(self.settings, "conversation_history_limit", 5))))

            # Live search is optional:
            # - real-time questions (harga/berita/cuaca/jadwal)
            # - general questions that benefit from up-to-date context.
            need_search = self.settings.live_search_enabled and self._needs_live_search(user_text)

            async def _maybe_live_search() -> str | None:
                if need_search:
                    return await self.live_search.search_context(user_text)
                return None

            # Run DB history fetch and live search in parallel (skip history when possible)
            async def _maybe_history() -> list:
                if can_skip_history:
                    return []
                return await self.db.get_messages(session_id, limit=history_limit)

            messages_list, live_search_context = await asyncio.gather(
                _maybe_history(),
                _maybe_live_search(),
            )

            # History already limited to last N by DB query
            history = [
                {"role": message.role.value, "content": message.content}
                for message in messages_list
            ]

            llm_hard_timeout = max(
                4.0,
                float(getattr(self.settings, "conversation_llm_hard_timeout_seconds", 18.0)),
            )
            try:
                intent_output = await asyncio.wait_for(
                    self.llm.generate_intent(
                        user_text=query_text,
                        history=history,
                        knowledge_context=None,
                        grounded_answer=None,
                        info_query=False,
                        live_search_context=live_search_context,
                        force_llm=force_llm,
                        company_query=False,
                    ),
                    timeout=llm_hard_timeout,
                )
            except TimeoutError:
                logger.warning(
                    "llm_hard_timeout session_id=%s timeout_seconds=%.1f",
                    session_id,
                    llm_hard_timeout,
                )
                intent_output = self.llm._heuristic_response(query_text, timeout_fallback=True)
            logger.info(
                "llm_output session_id=%s intent=%s response_chars=%s",
                session_id,
                intent_output.intent.value,
                len(intent_output.response or ""),
            )

            # If force_reset() happened while this request was processing,
            # stop cleanly and avoid writing stale results.
            if reset_epoch_at_start != self._reset_epoch:
                return ConversationReply(
                    session_id=session_id,
                    response="Sesi sempat direset. Mohon ulangi pertanyaan Anda.",
                    intent=IntentType.NONE,
                    state=self.state_machine.state,
                )

            guardrail_out = self.guardrail.check_output(intent_output.response)
            if guardrail_out is not None:
                intent_output = IntentOutput(
                    response=guardrail_out.response,
                    intent=IntentType.REQUEST_GENERAL_INFO,
                    target_employee=None,
                )

            if (
                fastpath_enabled
                and normalized_query
                and intent_output.intent == IntentType.REQUEST_GENERAL_INFO
            ):
                self.fast_path.set_l1(
                    key=normalized_query,
                    response=intent_output.response,
                    intent=intent_output.intent.value,
                )
                if self.settings.fastpath_l2_enabled and self.settings.embedding_enabled:
                    if semantic_query_embedding is None:
                        try:
                            semantic_query_embedding = await self.embedding.embed_text(normalized_query)
                        except Exception:
                            semantic_query_embedding = None
                    if semantic_query_embedding:
                        self.fast_path.set_l2(
                            key=normalized_query,
                            response=intent_output.response,
                            intent=intent_output.intent.value,
                            embedding=semantic_query_embedding,
                        )

            if intent_output.intent == IntentType.REQUEST_CONTACT_EMPLOYEE:
                # Log pre-contact acknowledgement, then run contact flow
                await self.db.add_message(session_id, Role.ASSISTANT, intent_output.response)
                self.state_machine.transition(KioskState.PROCESSING_ACTION)
                final_response, action_status = await self._handle_contact_employee(
                    session_id=session_id,
                    employee_name=intent_output.target_employee or "pegawai terkait",
                    visitor_name=session.visitor_name,
                )
                await self.db.add_message(session_id, Role.ASSISTANT, final_response)
                self._trigger_tts_background(session_id, final_response)
                self.state_machine.transition(KioskState.CONVERSING)
                return ConversationReply(
                    session_id=session_id,
                    response=final_response,
                    intent=intent_output.intent,
                    target_employee=intent_output.target_employee,
                    action_status=action_status,
                    tts_audio_path=None,
                    state=self.state_machine.state,
                )

            if intent_output.intent == IntentType.END_SESSION:
                await self.db.add_message(session_id, Role.ASSISTANT, intent_output.response)
                _, goodbye_text, audio_path = await self.end_session(
                    session_id=session_id,
                    reason="user_requested",
                    goodbye_text=intent_output.response,
                )
                return ConversationReply(
                    session_id=session_id,
                    response=goodbye_text,
                    intent=IntentType.END_SESSION,
                    tts_audio_path=audio_path,
                    state=self.state_machine.state,
                )

            await self.db.add_message(session_id, Role.ASSISTANT, intent_output.response)
            self._trigger_tts_background(session_id, intent_output.response)
            return ConversationReply(
                session_id=session_id,
                response=intent_output.response,
                intent=intent_output.intent,
                target_employee=intent_output.target_employee,
                tts_audio_path=None,
                state=self.state_machine.state,
            )
        finally:
            self._busy_sessions.discard(session_id)

    async def end_session(
        self, session_id: str, reason: str, goodbye_text: str | None = None
    ) -> tuple[SessionSummary, str, str | None]:
        await self._assert_session(session_id)
        if self.state_machine.state in {
            KioskState.CONVERSING,
            KioskState.PROCESSING_ACTION,
            KioskState.FACE_DETECTED,
            KioskState.PROXIMITY_DETECTED,
            KioskState.FACE_SCANNING,
            KioskState.GREETING,
        }:
            self.state_machine.transition(KioskState.SESSION_END)

        goodbye = goodbye_text or "Terima kasih, sampai jumpa."
        audio_path: str | None = None
        silent_reasons = {"visitor_left", "auto_idle", "force_reset"}
        if reason not in silent_reasons:
            try:
                self._trigger_tts_background(session_id, goodbye)
                audio_path = None
            except Exception:
                audio_path = None

        summary = await self.db.end_session(session_id, reason)
        self._busy_sessions.discard(session_id)
        self.active_session_id = None
        self._clear_visit_flow(session_id)
        self._clear_session_context(session_id)
        if reason in {"visitor_left", "auto_idle", "force_reset"}:
            self._last_greeting_at = None
        self.state_machine.transition(KioskState.IDLE)
        return summary, goodbye, audio_path

    async def _handle_contact_employee(
        self,
        session_id: str,
        employee_name: str,
        visitor_name: str,
        visitor_phone: str | None = None,
        visitor_company: str | None = None,
        visit_purpose: str | None = None,
        appointment_status: str | None = None,
        department: str | None = None,
    ) -> tuple[str, str]:
        wa_message = self._build_whatsapp_message(
            employee_name=employee_name,
            visitor_name=visitor_name,
            phone=visitor_phone or "-",
            company=visitor_company,
            purpose=visit_purpose or "Konsultasi",
            appointment=appointment_status,
            department=department,
        )
        status, detail = await self.wa.notify_employee(
            visitor_name=visitor_name,
            employee_name=employee_name,
            session_id=session_id,
            message=wa_message,
        )
        await self.db.log_call(session_id, employee_name, status=status, detail=detail)
        await self.db.add_visit_request(
            session_id=session_id,
            employee_name=employee_name,
            department=department,
            appointment_status=appointment_status,
            visitor_name=visitor_name,
            visitor_phone=visitor_phone or "-",
            visitor_company=visitor_company,
            visit_purpose=visit_purpose or "Konsultasi",
            wa_status=status,
            wa_detail=detail,
        )
        return self._build_waiting_response(employee_name, department, status), status

    async def _microphone_check(self) -> tuple[bool, str]:
        # [F2] Hardware stub â€” always returns True for local dev.
        # Replace with real pyaudio/sounddevice enumeration for production.
        return True, "microphone ready (stub â€” hardware not verified)"

    async def _session_watchdog(self) -> None:
        """[L2] Background loop: auto-end sessions that timed out without user activity.
        Runs every 30 s and force-resets if the active session has been inactive
        longer than session_timeout_seconds.
        """
        while True:
            try:
                await asyncio.sleep(30)
                if self.active_session_id:
                    session = await self.db.get_session(self.active_session_id)
                    if session and session.ended_at is None:
                        inactive = utc_now() - session.last_activity
                        if inactive > timedelta(seconds=self.settings.session_timeout_seconds):
                            await self.force_reset()
            except asyncio.CancelledError:
                return  # clean shutdown
            except Exception:
                pass  # never let the watchdog crash the server

    @staticmethod
    def _needs_live_search(text: str) -> bool:
        """Only trigger DuckDuckGo search for queries that require real-time data."""
        real_time_keywords = {
            "berita", "news", "terbaru", "terkini", "hari ini", "sekarang",
            "today", "current", "latest", "update", "harga", "price",
            "cuaca", "weather", "jadwal", "schedule",
        }
        lowered = text.lower()
        return any(kw in lowered for kw in real_time_keywords)

    async def _assert_timeout(self, session_id: str) -> None:
        session = await self._assert_session(session_id)
        inactive = utc_now() - session.last_activity
        if inactive > timedelta(seconds=self.settings.session_timeout_seconds):
            raise TimeoutError("Session timeout due to inactivity")

    async def _assert_session(self, session_id: str):
        session = await self.db.get_session(session_id)
        if not session:
            raise ValueError("Session not found")
        if session.ended_at is not None:
            raise ValueError("Session already ended")
        return session

    async def _assert_and_validate(self, session_id: str):
        """Single DB call: validates session exists, not ended, and not timed out."""
        session = await self.db.get_session(session_id)
        if not session:
            raise ValueError("Session not found")
        if session.ended_at is not None:
            raise ValueError("Session already ended")
        inactive = utc_now() - session.last_activity
        if inactive > timedelta(seconds=self.settings.session_timeout_seconds):
            raise TimeoutError("Session timeout due to inactivity")
        return session

    async def force_reset(self) -> None:
        """Force state machine back to IDLE and clear busy flags.

        Safe to call at any time â€” used by the /system/reset endpoint so the UI
        can recover from a stuck CONVERSING / PROCESSING_ACTION state.
        """
        self._reset_epoch += 1
        self._busy_sessions.clear()
        self._last_greeting_at = None
        if self.active_session_id:
            try:
                await self.db.end_session(self.active_session_id, reason="force_reset")
            except Exception:
                pass
            self._clear_visit_flow(self.active_session_id)
            self._clear_session_context(self.active_session_id)
            self.active_session_id = None
        # Drive state machine back to IDLE through any intermediate states
        self.state_machine.force_idle()

    async def get_status(self) -> SystemStatus:
        return SystemStatus(
            state=self.state_machine.state,
            fallback_mode=self.fallback_mode,
            active_session_id=self.active_session_id,
            total_sessions=await self.db.session_count(),
        )

    async def get_session_summary(self, session_id: str) -> SessionSummary:
        session = await self.db.get_session(session_id)
        if not session:
            raise ValueError("Session not found")
        return SessionSummary(
            session_id=session.session_id,
            visitor_name=session.visitor_name,
            recognized=session.recognized,
            started_at=session.started_at,
            ended_at=session.ended_at,
            reason=session.reason,
        )

    async def get_messages(self, session_id: str):
        if not await self.db.get_session(session_id):
            raise ValueError("Session not found")
        return await self.db.get_messages(session_id)

    @staticmethod
    def _parse_iso_datetime(value: str | None) -> datetime | None:
        if not value:
            return None
        try:
            normalized = value.replace("Z", "+00:00")
            return datetime.fromisoformat(normalized)
        except Exception:
            return None

    async def get_dashboard_overview(self, force_refresh: bool = False) -> DashboardOverviewOut:
        now_monotonic = time.monotonic()
        if (
            not force_refresh
            and self._dashboard_overview_cache is not None
            and (now_monotonic - self._dashboard_overview_cached_at) <= self._dashboard_overview_cache_ttl_seconds
        ):
            return self._dashboard_overview_cache

        now = utc_now()
        today = now.date()
        window_start = now - timedelta(days=6)
        sessions = await self.db.list_sessions(date_from=window_start, date_to=None, limit=1500)

        total_today = 0
        recognized_today = 0
        unknown_today = 0
        usage_map: dict[str, dict[str, int]] = {}
        for offset in range(6, -1, -1):
            day = (today - timedelta(days=offset)).isoformat()
            usage_map[day] = {"total": 0, "recognized": 0, "unknown": 0}

        for session in sessions:
            started = self._parse_iso_datetime(str(session.get("started_at", "")))
            if started is None:
                continue
            day_key = started.date().isoformat()
            is_recognized = bool(session.get("recognized", False))
            if day_key in usage_map:
                usage_map[day_key]["total"] += 1
                if is_recognized:
                    usage_map[day_key]["recognized"] += 1
                else:
                    usage_map[day_key]["unknown"] += 1
            if started.date() == today:
                total_today += 1
                if is_recognized:
                    recognized_today += 1
                else:
                    unknown_today += 1

        trend = [
            DashboardTrendPoint(
                date=day,
                total_visitors=counts["total"],
                recognized_visitors=counts["recognized"],
                unknown_visitors=counts["unknown"],
            )
            for day, counts in usage_map.items()
        ]

        overview = DashboardOverviewOut(
            total_visitors_today=total_today,
            recognized_today=recognized_today,
            unknown_today=unknown_today,
            active_session=self.active_session_id is not None,
            system_state=self.state_machine.state,
            total_sessions=await self.db.session_count(),
            usage_last_7_days=trend,
        )
        self._dashboard_overview_cache = overview
        self._dashboard_overview_cached_at = now_monotonic
        return overview

    async def list_visitor_logs(
        self,
        date_from: datetime | None = None,
        date_to: datetime | None = None,
        limit: int = 100,
    ) -> VisitorLogListOut:
        sessions = await self.db.list_sessions(date_from=date_from, date_to=date_to, limit=limit)
        items: list[VisitorLogOut] = []
        now = utc_now()

        for session in sessions:
            session_id = str(session.get("session_id", ""))
            started = self._parse_iso_datetime(str(session.get("started_at", "")))
            ended = self._parse_iso_datetime(str(session.get("ended_at", ""))) if session.get("ended_at") else None
            messages = await self.db.get_messages(session_id, limit=100)

            first_question = ""
            last_response = ""
            for message in messages:
                if message.role == Role.USER and not first_question:
                    first_question = message.content
                if message.role == Role.ASSISTANT:
                    last_response = message.content

            if not first_question:
                first_question = "-"
            if not last_response:
                last_response = "-"

            if started is None:
                interaction_seconds = 0
            else:
                end_point = ended or now
                interaction_seconds = max(0, int((end_point - started).total_seconds()))

            items.append(
                VisitorLogOut(
                    session_id=session_id,
                    started_at=str(session.get("started_at", "")),
                    ended_at=str(session.get("ended_at", "")) if session.get("ended_at") else None,
                    visitor_name=str(session.get("visitor_name", "Visitor")),
                    face_status="recognized" if bool(session.get("recognized", False)) else "unknown",
                    first_question=first_question,
                    last_response=last_response,
                    interaction_seconds=interaction_seconds,
                    reason=str(session.get("reason", "")) if session.get("reason") else None,
                )
            )

        return VisitorLogListOut(total=len(items), items=items)

    async def get_service_status_panel(self, force_refresh: bool = False) -> ServiceStatusPanelOut:
        now = time.monotonic()
        if (
            not force_refresh
            and self._service_status_cache is not None
            and (now - self._service_status_cached_at) <= self._service_status_cache_ttl_seconds
        ):
            return self._service_status_cache

        reports = await self.run_health_checks(per_check_timeout_seconds=1.2)
        services: list[ServiceStatusOut] = []
        for report in reports:
            if report.ok:
                status = "active"
            elif report.critical:
                status = "error"
            else:
                status = "warning"
            services.append(
                ServiceStatusOut(
                    service=report.service,
                    status=status,
                    detail=report.detail,
                    critical=report.critical,
                )
            )
        panel = ServiceStatusPanelOut(
            state=self.state_machine.state,
            fallback_mode=self.fallback_mode,
            services=services,
        )
        self._service_status_cache = panel
        self._service_status_cached_at = now
        return panel

    async def list_visit_requests(self, limit: int = 100) -> list[VisitRequestOut]:
        rows = await self.db.list_visit_requests(limit=limit)
        return [VisitRequestOut(**row) for row in rows]

    async def list_employees(self, active_only: bool = False) -> list[EmployeeOut]:
        rows = await self.db.list_employees(active_only=active_only)
        return [EmployeeOut(**row) for row in rows]

    async def create_employee(
        self,
        display_name: str,
        department: str,
        whatsapp_number: str,
        is_active: bool = True,
    ) -> EmployeeOut:
        row = await self.db.add_employee(
            display_name=display_name,
            department=department,
            whatsapp_number=whatsapp_number,
            is_active=is_active,
        )
        return EmployeeOut(**row)

    async def update_employee(
        self,
        employee_id: str,
        display_name: str | None = None,
        department: str | None = None,
        whatsapp_number: str | None = None,
        is_active: bool | None = None,
    ) -> EmployeeOut:
        row = await self.db.update_employee(
            employee_id=employee_id,
            display_name=display_name,
            department=department,
            whatsapp_number=whatsapp_number,
            is_active=is_active,
        )
        return EmployeeOut(**row)

    async def delete_employee(self, employee_id: str) -> None:
        await self.db.delete_employee(employee_id)

    def get_admin_settings(self) -> AdminSettingsOut:
        return AdminSettingsOut(
            face_recognition_enabled=bool(self.face_recognition_enabled),
            face_match_threshold=float(self.settings.face_match_threshold),
            face_uncertain_threshold=float(self.settings.face_uncertain_threshold),
            session_timeout_seconds=int(self.settings.session_timeout_seconds),
            greeting_guest_template=self.greeting_guest_template,
            greeting_recognized_template=self.greeting_recognized_template,
            system_language=self.system_language,
        )

    def update_admin_settings(self, payload: AdminSettingsUpdate) -> AdminSettingsOut:
        if payload.face_recognition_enabled is not None:
            self.face_recognition_enabled = bool(payload.face_recognition_enabled)
        if payload.face_match_threshold is not None:
            self.settings.face_match_threshold = float(payload.face_match_threshold)
        if payload.face_uncertain_threshold is not None:
            self.settings.face_uncertain_threshold = float(payload.face_uncertain_threshold)
        if (
            self.settings.face_uncertain_threshold > self.settings.face_match_threshold
        ):
            self.settings.face_uncertain_threshold = self.settings.face_match_threshold
        if payload.session_timeout_seconds is not None:
            self.settings.session_timeout_seconds = int(payload.session_timeout_seconds)
        if payload.greeting_guest_template is not None:
            self.greeting_guest_template = payload.greeting_guest_template.strip() or self.GUEST_GREETING_TEXT
        if payload.greeting_recognized_template is not None:
            template = payload.greeting_recognized_template.strip()
            if "{name}" not in template:
                raise ValueError("greeting_recognized_template harus mengandung placeholder {name}. Contoh: Selamat {time_of_day} {name}, ada yang bisa saya bantu?")
            self.greeting_recognized_template = template
        if payload.system_language is not None:
            self.system_language = payload.system_language.strip() or "id-ID"
        return self.get_admin_settings()

    def get_fastpath_metrics(self) -> dict[str, object]:
        stats = self.fast_path.stats_snapshot()
        return {
            "enabled": bool(self.settings.fastpath_enabled),
            "router": {
                "min_confidence": float(stats.get("router_min_confidence", 0.0)),
            },
            "l1": {
                "enabled": bool(stats.get("l1_enabled", True)),
                "size": int(stats.get("l1_size", 0)),
                "max_items": int(stats.get("l1_max_items", 0)),
                "hit": int(stats.get("l1_hit", 0)),
                "miss": int(stats.get("l1_miss", 0)),
                "hit_rate": float(stats.get("l1_hit_rate", 0.0)),
            },
            "l2": {
                "enabled": bool(stats.get("l2_enabled", False)),
                "size": int(stats.get("l2_size", 0)),
                "max_items": int(stats.get("l2_max_items", 0)),
                "hit": int(stats.get("l2_hit", 0)),
                "miss": int(stats.get("l2_miss", 0)),
                "hit_rate": float(stats.get("l2_hit_rate", 0.0)),
                "min_similarity": float(stats.get("l2_min_similarity", 0.0)),
            },
            "retrieval_cache": {
                "size": int(stats.get("retrieval_cache_size", 0)),
                "max_items": int(stats.get("retrieval_cache_max_items", 0)),
                "hit": int(stats.get("retrieval_hit", 0)),
                "miss": int(stats.get("retrieval_miss", 0)),
                "hit_rate": float(stats.get("retrieval_hit_rate", 0.0)),
            },
        }

    async def run_control_action(self, action: str) -> ControlActionOut:
        normalized = action.strip().lower().replace("_", "-").replace(" ", "-")
        if normalized == "restart-ai-service":
            await self.boot()
            return ControlActionOut(action=normalized, ok=True, message="AI service restarted")
        if normalized == "restart-face-recognition":
            count = await self._reload_face_model()
            return ControlActionOut(
                action=normalized,
                ok=True,
                message="Face recognition engine restarted",
                detail=f"trained_samples={count}",
            )
        if normalized in {"reload-knowledge-base", "reindex-knowledge-document"}:
            count = await self._reload_knowledge_chunks()
            self.llm.clear_cache()
            self.fast_path.clear_retrieval_cache()
            return ControlActionOut(
                action=normalized,
                ok=True,
                message="Knowledge index reloaded",
                detail=f"total_chunks={count}",
            )
        if normalized == "clear-cache":
            self.llm.clear_cache()
            self.fast_path.clear_all()
            return ControlActionOut(action=normalized, ok=True, message="LLM + fast-path cache cleared")
        if normalized == "diagnostics":
            status = await self.get_service_status_panel(force_refresh=True)
            bad_services = [service.service for service in status.services if service.status != "active"]
            detail = ", ".join(bad_services) if bad_services else "all services active"
            return ControlActionOut(
                action=normalized,
                ok=True,
                message="Diagnostics completed",
                detail=detail,
            )
        raise ValueError(f"unsupported control action: {action}")
