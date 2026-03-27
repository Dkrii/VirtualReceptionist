from __future__ import annotations

from datetime import datetime, timezone
from typing import Protocol
from uuid import uuid4

try:
    import asyncpg
except ImportError:  # pragma: no cover - depends on local env
    asyncpg = None  # type: ignore[assignment]

from app.models import MessageRecord, Role, SessionRecord, SessionSummary


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class DatabaseService(Protocol):
    async def init(self) -> None:
        ...

    async def close(self) -> None:
        ...

    async def health_check(self) -> tuple[bool, str]:
        ...

    async def create_session(self, visitor_name: str, recognized: bool) -> SessionRecord:
        ...

    async def touch_session(self, session_id: str) -> None:
        ...

    async def add_message(self, session_id: str, role: Role, content: str) -> MessageRecord:
        ...

    async def get_messages(self, session_id: str, limit: int | None = None) -> list[MessageRecord]:
        ...

    async def get_session(self, session_id: str) -> SessionRecord | None:
        ...

    async def end_session(self, session_id: str, reason: str) -> SessionSummary:
        ...

    async def log_call(
        self, session_id: str, employee_name: str, status: str, detail: str
    ) -> None:
        ...

    async def list_call_logs(self, limit: int = 50) -> list[dict]:
        ...

    async def add_visit_request(
        self,
        session_id: str,
        employee_name: str,
        department: str | None,
        appointment_status: str | None,
        visitor_name: str,
        visitor_phone: str,
        visitor_company: str | None,
        visit_purpose: str,
        wa_status: str,
        wa_detail: str,
    ) -> dict:
        ...

    async def list_visit_requests(self, limit: int = 100) -> list[dict]:
        ...

    async def add_employee(
        self,
        display_name: str,
        department: str,
        whatsapp_number: str,
        is_active: bool = True,
    ) -> dict:
        ...

    async def list_employees(self, active_only: bool = False) -> list[dict]:
        ...

    async def update_employee(
        self,
        employee_id: str,
        display_name: str | None = None,
        department: str | None = None,
        whatsapp_number: str | None = None,
        is_active: bool | None = None,
    ) -> dict:
        ...

    async def delete_employee(self, employee_id: str) -> None:
        ...

    async def add_faq(
        self,
        question: str,
        answer: str,
        keywords: list[str] | None = None,
        is_active: bool = True,
    ) -> dict:
        ...

    async def list_faqs(self, active_only: bool = False) -> list[dict]:
        ...

    async def update_faq(
        self,
        faq_id: int,
        question: str | None = None,
        answer: str | None = None,
        keywords: list[str] | None = None,
        is_active: bool | None = None,
    ) -> dict:
        ...

    async def delete_faq(self, faq_id: int) -> None:
        ...

    async def session_count(self) -> int:
        ...

    async def list_sessions(
        self,
        date_from: datetime | None = None,
        date_to: datetime | None = None,
        limit: int = 200,
    ) -> list[dict]:
        ...

    async def add_document(
        self,
        name: str,
        source: str,
        mime_type: str,
        category: str | None = None,
        department: str | None = None,
        floor: str | None = None,
        tags: list[str] | None = None,
    ) -> int:
        ...

    async def update_visit_request_status(
        self,
        request_id: str,
        wa_status: str,
        wa_detail: str,
    ) -> dict:
        ...

    async def add_chunk(self, doc_id: int, chunk_index: int, content: str) -> int:
        ...

    async def list_chunks_without_embeddings(
        self,
        doc_id: int | None = None,
        limit: int = 200,
    ) -> list[tuple[int, str, str, int]]:
        """Returns list of (chunk_id, doc_name, content, chunk_index)."""
        ...

    async def update_chunk_embedding(self, chunk_id: int, embedding: list[float]) -> None:
        ...

    async def search_chunks_by_embedding(
        self,
        query_embedding: list[float],
        top_k: int = 3,
    ) -> list[tuple[int, str, str, float]]:
        """Returns list of (chunk_id, doc_name, content, similarity)."""
        ...

    async def embedding_health_check(self) -> tuple[bool, str]:
        ...

    async def list_documents(self) -> list[dict]:
        ...

    async def get_document_preview(self, doc_id: int, limit_chunks: int = 3) -> list[str]:
        ...

    async def delete_document(self, doc_id: int) -> None:
        ...

    async def get_all_chunks(self) -> list[tuple[int, int, str, str, int]]:
        """Returns list of (chunk_id, doc_id, doc_name, content, chunk_index)."""
        ...

    async def add_face_profile(
        self,
        profile_id: str,
        display_name: str,
        is_active: bool = True,
    ) -> dict:
        ...

    async def add_face_sample(
        self,
        sample_id: str,
        profile_id: str,
        file_path: str,
        image_sha256: str,
    ) -> dict:
        ...

    async def list_face_profiles(self) -> list[dict]:
        ...

    async def list_face_samples(self, profile_id: str | None = None) -> list[dict]:
        ...

    async def delete_face_profile(self, profile_id: str) -> None:
        ...

    async def update_face_profile_name(self, profile_id: str, display_name: str) -> dict:
        ...


class InMemoryDatabaseService:
    """
    Lightweight local storage placeholder.
    Replace with PostgreSQL implementation while keeping this interface.
    """

    def __init__(self, configured_database_url: str, safe_database_url: str) -> None:
        self.configured_database_url = configured_database_url
        self.safe_database_url = safe_database_url
        self._sessions: dict[str, SessionRecord] = {}
        self._messages: dict[str, list[MessageRecord]] = {}
        self._call_logs: list[dict[str, str]] = []
        self._visit_requests: list[dict[str, str | None]] = []
        self._employees: dict[str, dict[str, str | bool]] = {}
        self._faqs: dict[int, dict] = {}
        self._documents: dict[int, dict] = {}
        self._doc_chunks: list[dict] = []
        self._faq_id_seq: int = 0
        self._doc_id_seq: int = 0
        self._chunk_id_seq: int = 0
        self._face_profiles: dict[str, dict] = {}
        self._face_samples: dict[str, dict] = {}

    async def init(self) -> None:
        return

    async def close(self) -> None:
        return

    async def health_check(self) -> tuple[bool, str]:
        return True, f"in-memory DB ready (configured target: {self.safe_database_url})"

    async def create_session(self, visitor_name: str, recognized: bool) -> SessionRecord:
        now = utc_now()
        session = SessionRecord(
            session_id=str(uuid4()),
            visitor_name=visitor_name,
            recognized=recognized,
            started_at=now,
            last_activity=now,
        )
        self._sessions[session.session_id] = session
        self._messages[session.session_id] = []
        return session

    async def touch_session(self, session_id: str) -> None:
        session = self._sessions[session_id]
        session.last_activity = utc_now()

    async def add_message(self, session_id: str, role: Role, content: str) -> MessageRecord:
        message = MessageRecord(
            message_id=str(uuid4()),
            session_id=session_id,
            role=role,
            content=content,
            created_at=utc_now(),
        )
        self._messages.setdefault(session_id, []).append(message)
        await self.touch_session(session_id)
        return message

    async def get_messages(self, session_id: str, limit: int | None = None) -> list[MessageRecord]:
        msgs = self._messages.get(session_id, [])
        if limit is not None:
            return msgs[-limit:]
        return list(msgs)

    async def get_session(self, session_id: str) -> SessionRecord | None:
        return self._sessions.get(session_id)

    async def end_session(self, session_id: str, reason: str) -> SessionSummary:
        session = self._sessions[session_id]
        session.ended_at = utc_now()
        session.reason = reason
        return SessionSummary(
            session_id=session.session_id,
            visitor_name=session.visitor_name,
            recognized=session.recognized,
            started_at=session.started_at,
            ended_at=session.ended_at,
            reason=reason,
        )

    async def log_call(
        self, session_id: str, employee_name: str, status: str, detail: str
    ) -> None:
        self._call_logs.append(
            {
                "session_id": session_id,
                "employee_name": employee_name,
                "status": status,
                "detail": detail,
                "created_at": utc_now().isoformat(),
            }
        )

    async def list_call_logs(self, limit: int = 50) -> list[dict]:
        records = self._call_logs[-max(1, limit):]
        result: list[dict] = []
        for item in reversed(records):
            session = self._sessions.get(item["session_id"])
            result.append(
                {
                    "session_id": item["session_id"],
                    "visitor_name": session.visitor_name if session else "-",
                    "employee_name": item["employee_name"],
                    "status": item["status"],
                    "detail": item["detail"],
                    "created_at": item["created_at"],
                }
            )
        return result

    async def add_visit_request(
        self,
        session_id: str,
        employee_name: str,
        department: str | None,
        appointment_status: str | None,
        visitor_name: str,
        visitor_phone: str,
        visitor_company: str | None,
        visit_purpose: str,
        wa_status: str,
        wa_detail: str,
    ) -> dict:
        record = {
            "request_id": str(uuid4()),
            "session_id": session_id,
            "employee_name": employee_name,
            "department": department,
            "appointment_status": appointment_status,
            "visitor_name": visitor_name,
            "visitor_phone": visitor_phone,
            "visitor_company": visitor_company,
            "visit_purpose": visit_purpose,
            "wa_status": wa_status,
            "wa_detail": wa_detail,
            "created_at": utc_now().isoformat(),
        }
        self._visit_requests.append(record)
        return dict(record)

    async def list_visit_requests(self, limit: int = 100) -> list[dict]:
        records = self._visit_requests[-max(1, limit):]
        return [dict(item) for item in reversed(records)]

    async def update_visit_request_status(
        self,
        request_id: str,
        wa_status: str,
        wa_detail: str,
    ) -> dict:
        for record in self._visit_requests:
            if str(record.get("request_id", "")) != request_id:
                continue
            record["wa_status"] = wa_status
            record["wa_detail"] = wa_detail
            return dict(record)
        raise ValueError("visit request not found")

    async def add_employee(
        self,
        display_name: str,
        department: str,
        whatsapp_number: str,
        is_active: bool = True,
    ) -> dict:
        now = utc_now().isoformat()
        employee_id = str(uuid4())
        record = {
            "employee_id": employee_id,
            "display_name": display_name,
            "department": department,
            "whatsapp_number": whatsapp_number,
            "is_active": bool(is_active),
            "created_at": now,
            "updated_at": now,
        }
        self._employees[employee_id] = record
        return dict(record)

    async def list_employees(self, active_only: bool = False) -> list[dict]:
        items = [dict(item) for item in self._employees.values()]
        if active_only:
            items = [item for item in items if bool(item.get("is_active", False))]
        items.sort(key=lambda item: str(item.get("created_at", "")), reverse=True)
        return items

    async def update_employee(
        self,
        employee_id: str,
        display_name: str | None = None,
        department: str | None = None,
        whatsapp_number: str | None = None,
        is_active: bool | None = None,
    ) -> dict:
        existing = self._employees.get(employee_id)
        if existing is None:
            raise ValueError("employee not found")
        if display_name is not None:
            existing["display_name"] = display_name
        if department is not None:
            existing["department"] = department
        if whatsapp_number is not None:
            existing["whatsapp_number"] = whatsapp_number
        if is_active is not None:
            existing["is_active"] = bool(is_active)
        existing["updated_at"] = utc_now().isoformat()
        return dict(existing)

    async def delete_employee(self, employee_id: str) -> None:
        if employee_id not in self._employees:
            raise ValueError("employee not found")
        self._employees.pop(employee_id, None)

    async def add_faq(
        self,
        question: str,
        answer: str,
        keywords: list[str] | None = None,
        is_active: bool = True,
    ) -> dict:
        self._faq_id_seq += 1
        faq_id = self._faq_id_seq
        now = utc_now().isoformat()
        normalized_keywords = [
            str(item).strip()
            for item in (keywords or [])
            if str(item).strip()
        ]
        record = {
            "faq_id": faq_id,
            "question": question,
            "answer": answer,
            "keywords": normalized_keywords,
            "is_active": bool(is_active),
            "created_at": now,
            "updated_at": now,
        }
        self._faqs[faq_id] = record
        return dict(record)

    async def list_faqs(self, active_only: bool = False) -> list[dict]:
        items = [dict(item) for item in self._faqs.values()]
        if active_only:
            items = [item for item in items if bool(item.get("is_active", False))]
        items.sort(key=lambda item: str(item.get("updated_at", "")), reverse=True)
        return items

    async def update_faq(
        self,
        faq_id: int,
        question: str | None = None,
        answer: str | None = None,
        keywords: list[str] | None = None,
        is_active: bool | None = None,
    ) -> dict:
        existing = self._faqs.get(int(faq_id))
        if existing is None:
            raise ValueError("faq not found")
        if question is not None:
            existing["question"] = question
        if answer is not None:
            existing["answer"] = answer
        if keywords is not None:
            existing["keywords"] = [
                str(item).strip()
                for item in keywords
                if str(item).strip()
            ]
        if is_active is not None:
            existing["is_active"] = bool(is_active)
        existing["updated_at"] = utc_now().isoformat()
        return dict(existing)

    async def delete_faq(self, faq_id: int) -> None:
        key = int(faq_id)
        if key not in self._faqs:
            raise ValueError("faq not found")
        self._faqs.pop(key, None)

    async def session_count(self) -> int:
        return len(self._sessions)

    async def list_sessions(
        self,
        date_from: datetime | None = None,
        date_to: datetime | None = None,
        limit: int = 200,
    ) -> list[dict]:
        bounded_limit = max(1, limit)
        records = sorted(self._sessions.values(), key=lambda s: s.started_at, reverse=True)
        filtered: list[SessionRecord] = []
        for session in records:
            if date_from is not None and session.started_at < date_from:
                continue
            if date_to is not None and session.started_at > date_to:
                continue
            filtered.append(session)
            if len(filtered) >= bounded_limit:
                break
        return [
            {
                "session_id": s.session_id,
                "visitor_name": s.visitor_name,
                "recognized": s.recognized,
                "started_at": s.started_at.isoformat(),
                "ended_at": s.ended_at.isoformat() if s.ended_at else None,
                "reason": s.reason,
            }
            for s in filtered
        ]

    async def add_document(
        self,
        name: str,
        source: str,
        mime_type: str,
        category: str | None = None,
        department: str | None = None,
        floor: str | None = None,
        tags: list[str] | None = None,
    ) -> int:
        self._doc_id_seq += 1
        doc_id = self._doc_id_seq
        self._documents[doc_id] = {
            "doc_id": doc_id,
            "name": name,
            "source": source,
            "mime_type": mime_type,
            "total_chunks": 0,
            "created_at": utc_now().isoformat(),
            "category": category,
            "department": department,
            "floor": floor,
            "tags": [str(tag).strip() for tag in (tags or []) if str(tag).strip()],
        }
        return doc_id

    async def add_chunk(self, doc_id: int, chunk_index: int, content: str) -> int:
        self._chunk_id_seq += 1
        chunk_id = self._chunk_id_seq
        self._doc_chunks.append(
            {
                "chunk_id": chunk_id,
                "doc_id": doc_id,
                "chunk_index": chunk_index,
                "content": content,
                "embedding": None,
                "embedding_dim": None,
            }
        )
        if doc_id in self._documents:
            self._documents[doc_id]["total_chunks"] += 1
        return chunk_id

    async def list_chunks_without_embeddings(
        self,
        doc_id: int | None = None,
        limit: int = 200,
    ) -> list[tuple[int, str, str, int]]:
        bounded_limit = max(1, limit)
        rows: list[tuple[int, str, str, int]] = []
        for item in self._doc_chunks:
            if doc_id is not None and item["doc_id"] != doc_id:
                continue
            if item.get("embedding") is not None:
                continue
            rows.append(
                (
                    int(item["chunk_id"]),
                    str(self._documents.get(item["doc_id"], {}).get("name", item["doc_id"])),
                    str(item["content"]),
                    int(item["chunk_index"]),
                )
            )
            if len(rows) >= bounded_limit:
                break
        return rows

    async def update_chunk_embedding(self, chunk_id: int, embedding: list[float]) -> None:
        for item in self._doc_chunks:
            if item["chunk_id"] == chunk_id:
                item["embedding"] = [float(v) for v in embedding]
                item["embedding_dim"] = len(embedding)
                return

    @staticmethod
    def _cosine_similarity(left: list[float], right: list[float]) -> float:
        if not left or not right or len(left) != len(right):
            return 0.0
        dot = sum(a * b for a, b in zip(left, right))
        left_norm = sum(a * a for a in left) ** 0.5
        right_norm = sum(b * b for b in right) ** 0.5
        if left_norm == 0.0 or right_norm == 0.0:
            return 0.0
        return dot / (left_norm * right_norm)

    async def search_chunks_by_embedding(
        self,
        query_embedding: list[float],
        top_k: int = 3,
    ) -> list[tuple[int, str, str, float]]:
        scored: list[tuple[int, str, str, float]] = []
        for item in self._doc_chunks:
            emb = item.get("embedding")
            if not isinstance(emb, list):
                continue
            sim = self._cosine_similarity(query_embedding, emb)
            if sim <= 0.0:
                continue
            doc_name = str(self._documents.get(item["doc_id"], {}).get("name", item["doc_id"]))
            scored.append((int(item["chunk_id"]), doc_name, str(item["content"]), float(sim)))
        scored.sort(key=lambda row: row[3], reverse=True)
        return scored[: max(1, top_k)]

    async def embedding_health_check(self) -> tuple[bool, str]:
        total = len(self._doc_chunks)
        with_embedding = sum(1 for item in self._doc_chunks if item.get("embedding") is not None)
        return True, f"in-memory embeddings ready ({with_embedding}/{total} embedded chunks)"

    async def list_documents(self) -> list[dict]:
        return [dict(item) for item in self._documents.values()]

    async def get_document_preview(self, doc_id: int, limit_chunks: int = 3) -> list[str]:
        bounded_limit = max(1, limit_chunks)
        chunks = [c for c in self._doc_chunks if c["doc_id"] == doc_id]
        chunks.sort(key=lambda c: c["chunk_index"])
        return [str(c["content"]) for c in chunks[:bounded_limit]]

    async def delete_document(self, doc_id: int) -> None:
        self._documents.pop(doc_id, None)
        self._doc_chunks = [c for c in self._doc_chunks if c["doc_id"] != doc_id]

    async def get_all_chunks(self) -> list[tuple[int, int, str, str, int]]:
        return [
            (
                int(c["chunk_id"]),
                int(c["doc_id"]),
                str(self._documents.get(c["doc_id"], {}).get("name", c["doc_id"])),
                str(c["content"]),
                int(c["chunk_index"]),
            )
            for c in self._doc_chunks
        ]

    async def add_face_profile(
        self,
        profile_id: str,
        display_name: str,
        is_active: bool = True,
    ) -> dict:
        now = utc_now().isoformat()
        profile = self._face_profiles.get(profile_id)
        if profile:
            profile["display_name"] = display_name
            profile["is_active"] = is_active
            profile["updated_at"] = now
            return dict(profile)
        profile = {
            "profile_id": profile_id,
            "display_name": display_name,
            "is_active": is_active,
            "created_at": now,
            "updated_at": now,
        }
        self._face_profiles[profile_id] = profile
        return dict(profile)

    async def add_face_sample(
        self,
        sample_id: str,
        profile_id: str,
        file_path: str,
        image_sha256: str,
    ) -> dict:
        if profile_id not in self._face_profiles:
            raise ValueError("face profile not found")
        sample = {
            "sample_id": sample_id,
            "profile_id": profile_id,
            "file_path": file_path,
            "image_sha256": image_sha256,
            "created_at": utc_now().isoformat(),
        }
        self._face_samples[sample_id] = sample
        self._face_profiles[profile_id]["updated_at"] = utc_now().isoformat()
        return dict(sample)

    async def list_face_profiles(self) -> list[dict]:
        result: list[dict] = []
        for profile in self._face_profiles.values():
            sample_count = sum(
                1 for sample in self._face_samples.values()
                if sample["profile_id"] == profile["profile_id"]
            )
            item = dict(profile)
            item["sample_count"] = sample_count
            result.append(item)
        result.sort(key=lambda item: item["created_at"], reverse=True)
        return result

    async def list_face_samples(self, profile_id: str | None = None) -> list[dict]:
        samples = list(self._face_samples.values())
        if profile_id is not None:
            samples = [sample for sample in samples if sample["profile_id"] == profile_id]
        samples.sort(key=lambda item: item["created_at"], reverse=True)
        return [dict(sample) for sample in samples]

    async def delete_face_profile(self, profile_id: str) -> None:
        if profile_id not in self._face_profiles:
            raise ValueError("face profile not found")
        self._face_profiles.pop(profile_id, None)
        to_remove = [
            sample_id for sample_id, sample in self._face_samples.items()
            if sample["profile_id"] == profile_id
        ]
        for sample_id in to_remove:
            self._face_samples.pop(sample_id, None)

    async def update_face_profile_name(self, profile_id: str, display_name: str) -> dict:
        profile = self._face_profiles.get(profile_id)
        if profile is None:
            raise ValueError("face profile not found")
        profile["display_name"] = display_name
        profile["updated_at"] = utc_now().isoformat()
        return dict(profile)


class PostgresDatabaseService:
    def __init__(
        self,
        configured_database_url: str,
        safe_database_url: str,
        connect_timeout_seconds: float = 5.0,
        pool_min_size: int = 1,
        pool_max_size: int = 5,
        auto_init_schema: bool = True,
    ) -> None:
        self.configured_database_url = configured_database_url
        self.safe_database_url = safe_database_url
        self.connect_timeout_seconds = connect_timeout_seconds
        self.pool_min_size = pool_min_size
        self.pool_max_size = pool_max_size
        self.auto_init_schema = auto_init_schema
        self._pool: asyncpg.Pool | None = None

    async def init(self) -> None:
        await self._ensure_pool()
        if self.auto_init_schema:
            await self._init_schema()

    async def close(self) -> None:
        if self._pool is None:
            return
        await self._pool.close()
        self._pool = None

    async def health_check(self) -> tuple[bool, str]:
        if asyncpg is None:
            return False, "asyncpg not installed"
        try:
            await self._ensure_pool()
            assert self._pool is not None
            async with self._pool.acquire() as conn:
                await conn.execute("SELECT 1;")
            return True, f"postgres reachable ({self.safe_database_url})"
        except Exception as exc:
            return False, f"postgres unavailable: {exc}"

    async def embedding_health_check(self) -> tuple[bool, str]:
        await self._ensure_pool()
        assert self._pool is not None
        try:
            async with self._pool.acquire() as conn:
                ext = await conn.fetchval("SELECT EXISTS(SELECT 1 FROM pg_extension WHERE extname='vector');")
                col = await conn.fetchval(
                    """
                    SELECT EXISTS(
                        SELECT 1
                        FROM information_schema.columns
                        WHERE table_name='knowledge_chunks' AND column_name='embedding'
                    );
                    """
                )
                arr_col = await conn.fetchval(
                    """
                    SELECT EXISTS(
                        SELECT 1
                        FROM information_schema.columns
                        WHERE table_name='knowledge_chunks' AND column_name='embedding_arr'
                    );
                    """
                )
                if not (ext and col) and not arr_col:
                    return False, "vector retrieval not ready (pgvector/embedding_arr missing)"
                stats = await conn.fetchrow(
                    """
                    SELECT
                        COUNT(*)::INT AS total_chunks,
                        COUNT(*) FILTER (WHERE embedding_dim IS NOT NULL AND embedding_dim > 0)::INT AS embedded_chunks,
                        COALESCE(MAX(embedding_dim), 0)::INT AS max_dim
                    FROM knowledge_chunks;
                    """
                )
            total = int(stats["total_chunks"]) if stats else 0
            embedded = int(stats["embedded_chunks"]) if stats else 0
            max_dim = int(stats["max_dim"]) if stats else 0
            if ext and col:
                return True, f"pgvector ready ({embedded}/{total} embedded chunks, dim={max_dim})"
            return True, f"vector fallback ready (float8[]; {embedded}/{total} embedded chunks, dim={max_dim})"
        except Exception as exc:
            return False, f"pgvector check failed: {exc}"

    @staticmethod
    def _cosine_similarity(left: list[float], right: list[float]) -> float:
        if not left or not right or len(left) != len(right):
            return 0.0
        dot = sum(a * b for a, b in zip(left, right))
        left_norm = sum(a * a for a in left) ** 0.5
        right_norm = sum(b * b for b in right) ** 0.5
        if left_norm == 0.0 or right_norm == 0.0:
            return 0.0
        return dot / (left_norm * right_norm)

    async def create_session(self, visitor_name: str, recognized: bool) -> SessionRecord:
        await self._ensure_pool()
        assert self._pool is not None
        session = SessionRecord(
            session_id=str(uuid4()),
            visitor_name=visitor_name,
            recognized=recognized,
            started_at=utc_now(),
            last_activity=utc_now(),
        )
        async with self._pool.acquire() as conn:
            await conn.execute(
                """
                INSERT INTO sessions (
                    session_id, visitor_name, recognized, started_at, ended_at, last_activity, reason
                ) VALUES ($1, $2, $3, $4, NULL, $5, NULL);
                """,
                session.session_id,
                session.visitor_name,
                session.recognized,
                session.started_at,
                session.last_activity,
            )
        return session

    async def touch_session(self, session_id: str) -> None:
        await self._ensure_pool()
        assert self._pool is not None
        now = utc_now()
        async with self._pool.acquire() as conn:
            await conn.execute(
                "UPDATE sessions SET last_activity = $2 WHERE session_id = $1;",
                session_id,
                now,
            )

    async def add_message(self, session_id: str, role: Role, content: str) -> MessageRecord:
        await self._ensure_pool()
        assert self._pool is not None
        message = MessageRecord(
            message_id=str(uuid4()),
            session_id=session_id,
            role=role,
            content=content,
            created_at=utc_now(),
        )
        async with self._pool.acquire() as conn:
            async with conn.transaction():
                await conn.execute(
                    """
                    INSERT INTO messages (message_id, session_id, role, content, created_at)
                    VALUES ($1, $2, $3, $4, $5);
                    """,
                    message.message_id,
                    message.session_id,
                    message.role.value,
                    message.content,
                    message.created_at,
                )
                await conn.execute(
                    "UPDATE sessions SET last_activity = $2 WHERE session_id = $1;",
                    session_id,
                    utc_now(),
                )
        return message

    async def get_messages(self, session_id: str, limit: int | None = None) -> list[MessageRecord]:
        await self._ensure_pool()
        assert self._pool is not None
        if limit is not None:
            query = """
                SELECT message_id, session_id, role, content, created_at
                FROM (
                    SELECT message_id, session_id, role, content, created_at
                    FROM messages
                    WHERE session_id = $1
                    ORDER BY created_at DESC
                    LIMIT $2
                ) sub
                ORDER BY created_at ASC;
            """
            async with self._pool.acquire() as conn:
                rows = await conn.fetch(query, session_id, limit)
        else:
            async with self._pool.acquire() as conn:
                rows = await conn.fetch(
                    """
                    SELECT message_id, session_id, role, content, created_at
                    FROM messages
                    WHERE session_id = $1
                    ORDER BY created_at ASC;
                    """,
                    session_id,
                )
        return [
            MessageRecord(
                message_id=row["message_id"],
                session_id=row["session_id"],
                role=Role(row["role"]),
                content=row["content"],
                created_at=row["created_at"],
            )
            for row in rows
        ]

    async def get_session(self, session_id: str) -> SessionRecord | None:
        await self._ensure_pool()
        assert self._pool is not None
        async with self._pool.acquire() as conn:
            row = await conn.fetchrow(
                """
                SELECT session_id, visitor_name, recognized, started_at, ended_at, last_activity, reason
                FROM sessions
                WHERE session_id = $1;
                """,
                session_id,
            )
        if row is None:
            return None
        return SessionRecord(
            session_id=row["session_id"],
            visitor_name=row["visitor_name"],
            recognized=row["recognized"],
            started_at=row["started_at"],
            ended_at=row["ended_at"],
            last_activity=row["last_activity"],
            reason=row["reason"],
        )

    async def end_session(self, session_id: str, reason: str) -> SessionSummary:
        await self._ensure_pool()
        assert self._pool is not None
        ended_at = utc_now()
        async with self._pool.acquire() as conn:
            row = await conn.fetchrow(
                """
                UPDATE sessions
                SET ended_at = $2, reason = $3, last_activity = $2
                WHERE session_id = $1
                RETURNING session_id, visitor_name, recognized, started_at, ended_at, reason;
                """,
                session_id,
                ended_at,
                reason,
            )
        if row is None:
            raise ValueError("session not found")
        return SessionSummary(
            session_id=row["session_id"],
            visitor_name=row["visitor_name"],
            recognized=row["recognized"],
            started_at=row["started_at"],
            ended_at=row["ended_at"],
            reason=row["reason"],
        )

    async def log_call(
        self, session_id: str, employee_name: str, status: str, detail: str
    ) -> None:
        await self._ensure_pool()
        assert self._pool is not None
        async with self._pool.acquire() as conn:
            await conn.execute(
                """
                INSERT INTO call_logs (session_id, employee_name, status, detail, created_at)
                VALUES ($1, $2, $3, $4, $5);
                """,
                session_id,
                employee_name,
                status,
                detail,
                utc_now(),
            )

    async def list_call_logs(self, limit: int = 50) -> list[dict]:
        await self._ensure_pool()
        assert self._pool is not None
        bounded_limit = max(1, limit)
        async with self._pool.acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT
                    cl.session_id,
                    s.visitor_name,
                    cl.employee_name,
                    cl.status,
                    cl.detail,
                    cl.created_at
                FROM call_logs cl
                LEFT JOIN sessions s ON s.session_id = cl.session_id
                ORDER BY cl.created_at DESC
                LIMIT $1;
                """,
                bounded_limit,
            )
        return [
            {
                "session_id": row["session_id"],
                "visitor_name": row["visitor_name"] or "-",
                "employee_name": row["employee_name"],
                "status": row["status"],
                "detail": row["detail"],
                "created_at": row["created_at"].isoformat(),
            }
            for row in rows
        ]

    async def add_visit_request(
        self,
        session_id: str,
        employee_name: str,
        department: str | None,
        appointment_status: str | None,
        visitor_name: str,
        visitor_phone: str,
        visitor_company: str | None,
        visit_purpose: str,
        wa_status: str,
        wa_detail: str,
    ) -> dict:
        await self._ensure_pool()
        assert self._pool is not None
        request_id = str(uuid4())
        created_at = utc_now()
        async with self._pool.acquire() as conn:
            await conn.execute(
                """
                INSERT INTO visit_requests (
                    request_id,
                    session_id,
                    employee_name,
                    department,
                    appointment_status,
                    visitor_name,
                    visitor_phone,
                    visitor_company,
                    visit_purpose,
                    wa_status,
                    wa_detail,
                    created_at
                ) VALUES (
                    $1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12
                );
                """,
                request_id,
                session_id,
                employee_name,
                department,
                appointment_status,
                visitor_name,
                visitor_phone,
                visitor_company,
                visit_purpose,
                wa_status,
                wa_detail,
                created_at,
            )
        return {
            "request_id": request_id,
            "session_id": session_id,
            "employee_name": employee_name,
            "department": department,
            "appointment_status": appointment_status,
            "visitor_name": visitor_name,
            "visitor_phone": visitor_phone,
            "visitor_company": visitor_company,
            "visit_purpose": visit_purpose,
            "wa_status": wa_status,
            "wa_detail": wa_detail,
            "created_at": created_at.isoformat(),
        }

    async def list_visit_requests(self, limit: int = 100) -> list[dict]:
        await self._ensure_pool()
        assert self._pool is not None
        bounded_limit = max(1, limit)
        async with self._pool.acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT
                    request_id,
                    session_id,
                    employee_name,
                    department,
                    appointment_status,
                    visitor_name,
                    visitor_phone,
                    visitor_company,
                    visit_purpose,
                    wa_status,
                    wa_detail,
                    created_at
                FROM visit_requests
                ORDER BY created_at DESC
                LIMIT $1;
                """,
                bounded_limit,
            )
        return [
            {
                "request_id": row["request_id"],
                "session_id": row["session_id"],
                "employee_name": row["employee_name"],
                "department": row["department"],
                "appointment_status": row["appointment_status"],
                "visitor_name": row["visitor_name"],
                "visitor_phone": row["visitor_phone"],
                "visitor_company": row["visitor_company"],
                "visit_purpose": row["visit_purpose"],
                "wa_status": row["wa_status"],
                "wa_detail": row["wa_detail"],
                "created_at": row["created_at"].isoformat(),
            }
            for row in rows
        ]

    async def update_visit_request_status(
        self,
        request_id: str,
        wa_status: str,
        wa_detail: str,
    ) -> dict:
        await self._ensure_pool()
        assert self._pool is not None
        async with self._pool.acquire() as conn:
            row = await conn.fetchrow(
                """
                UPDATE visit_requests
                SET wa_status = $2, wa_detail = $3
                WHERE request_id = $1
                RETURNING
                    request_id,
                    session_id,
                    employee_name,
                    department,
                    appointment_status,
                    visitor_name,
                    visitor_phone,
                    visitor_company,
                    visit_purpose,
                    wa_status,
                    wa_detail,
                    created_at;
                """,
                request_id,
                wa_status,
                wa_detail,
            )
        if row is None:
            raise ValueError("visit request not found")
        return {
            "request_id": row["request_id"],
            "session_id": row["session_id"],
            "employee_name": row["employee_name"],
            "department": row["department"],
            "appointment_status": row["appointment_status"],
            "visitor_name": row["visitor_name"],
            "visitor_phone": row["visitor_phone"],
            "visitor_company": row["visitor_company"],
            "visit_purpose": row["visit_purpose"],
            "wa_status": row["wa_status"],
            "wa_detail": row["wa_detail"],
            "created_at": row["created_at"].isoformat(),
        }

    async def add_employee(
        self,
        display_name: str,
        department: str,
        whatsapp_number: str,
        is_active: bool = True,
    ) -> dict:
        await self._ensure_pool()
        assert self._pool is not None
        employee_id = str(uuid4())
        async with self._pool.acquire() as conn:
            row = await conn.fetchrow(
                """
                INSERT INTO employees (employee_id, display_name, department, whatsapp_number, is_active)
                VALUES ($1, $2, $3, $4, $5)
                RETURNING employee_id, display_name, department, whatsapp_number, is_active, created_at, updated_at;
                """,
                employee_id,
                display_name,
                department,
                whatsapp_number,
                is_active,
            )
        assert row is not None
        return {
            "employee_id": row["employee_id"],
            "display_name": row["display_name"],
            "department": row["department"],
            "whatsapp_number": row["whatsapp_number"],
            "is_active": bool(row["is_active"]),
            "created_at": row["created_at"].isoformat(),
            "updated_at": row["updated_at"].isoformat(),
        }

    async def list_employees(self, active_only: bool = False) -> list[dict]:
        await self._ensure_pool()
        assert self._pool is not None
        async with self._pool.acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT employee_id, display_name, department, whatsapp_number, is_active, created_at, updated_at
                FROM employees
                WHERE ($1::boolean = FALSE OR is_active = TRUE)
                ORDER BY created_at DESC;
                """,
                active_only,
            )
        return [
            {
                "employee_id": row["employee_id"],
                "display_name": row["display_name"],
                "department": row["department"],
                "whatsapp_number": row["whatsapp_number"],
                "is_active": bool(row["is_active"]),
                "created_at": row["created_at"].isoformat(),
                "updated_at": row["updated_at"].isoformat(),
            }
            for row in rows
        ]

    async def update_employee(
        self,
        employee_id: str,
        display_name: str | None = None,
        department: str | None = None,
        whatsapp_number: str | None = None,
        is_active: bool | None = None,
    ) -> dict:
        await self._ensure_pool()
        assert self._pool is not None
        async with self._pool.acquire() as conn:
            row = await conn.fetchrow(
                """
                UPDATE employees
                SET
                    display_name = COALESCE($2, display_name),
                    department = COALESCE($3, department),
                    whatsapp_number = COALESCE($4, whatsapp_number),
                    is_active = COALESCE($5, is_active),
                    updated_at = NOW()
                WHERE employee_id = $1
                RETURNING employee_id, display_name, department, whatsapp_number, is_active, created_at, updated_at;
                """,
                employee_id,
                display_name,
                department,
                whatsapp_number,
                is_active,
            )
        if row is None:
            raise ValueError("employee not found")
        return {
            "employee_id": row["employee_id"],
            "display_name": row["display_name"],
            "department": row["department"],
            "whatsapp_number": row["whatsapp_number"],
            "is_active": bool(row["is_active"]),
            "created_at": row["created_at"].isoformat(),
            "updated_at": row["updated_at"].isoformat(),
        }

    async def delete_employee(self, employee_id: str) -> None:
        await self._ensure_pool()
        assert self._pool is not None
        async with self._pool.acquire() as conn:
            row = await conn.fetchrow(
                """
                DELETE FROM employees
                WHERE employee_id = $1
                RETURNING employee_id;
                """,
                employee_id,
            )
        if row is None:
            raise ValueError("employee not found")

    async def add_faq(
        self,
        question: str,
        answer: str,
        keywords: list[str] | None = None,
        is_active: bool = True,
    ) -> dict:
        await self._ensure_pool()
        assert self._pool is not None
        normalized_keywords = [
            str(item).strip()
            for item in (keywords or [])
            if str(item).strip()
        ]
        async with self._pool.acquire() as conn:
            row = await conn.fetchrow(
                """
                INSERT INTO faqs (question, answer, keywords, is_active)
                VALUES ($1, $2, $3::TEXT[], $4)
                RETURNING faq_id, question, answer, keywords, is_active, created_at, updated_at;
                """,
                question,
                answer,
                normalized_keywords,
                is_active,
            )
        if row is None:
            raise RuntimeError("failed to insert faq")
        return {
            "faq_id": int(row["faq_id"]),
            "question": str(row["question"]),
            "answer": str(row["answer"]),
            "keywords": [str(item) for item in (row["keywords"] or [])],
            "is_active": bool(row["is_active"]),
            "created_at": row["created_at"].isoformat(),
            "updated_at": row["updated_at"].isoformat(),
        }

    async def list_faqs(self, active_only: bool = False) -> list[dict]:
        await self._ensure_pool()
        assert self._pool is not None
        async with self._pool.acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT faq_id, question, answer, keywords, is_active, created_at, updated_at
                FROM faqs
                WHERE ($1::boolean = FALSE OR is_active = TRUE)
                ORDER BY updated_at DESC, faq_id DESC;
                """,
                active_only,
            )
        return [
            {
                "faq_id": int(row["faq_id"]),
                "question": str(row["question"]),
                "answer": str(row["answer"]),
                "keywords": [str(item) for item in (row["keywords"] or [])],
                "is_active": bool(row["is_active"]),
                "created_at": row["created_at"].isoformat(),
                "updated_at": row["updated_at"].isoformat(),
            }
            for row in rows
        ]

    async def update_faq(
        self,
        faq_id: int,
        question: str | None = None,
        answer: str | None = None,
        keywords: list[str] | None = None,
        is_active: bool | None = None,
    ) -> dict:
        await self._ensure_pool()
        assert self._pool is not None
        normalized_keywords = None
        if keywords is not None:
            normalized_keywords = [
                str(item).strip()
                for item in keywords
                if str(item).strip()
            ]
        async with self._pool.acquire() as conn:
            row = await conn.fetchrow(
                """
                UPDATE faqs
                SET
                    question = COALESCE($2, question),
                    answer = COALESCE($3, answer),
                    keywords = COALESCE($4::TEXT[], keywords),
                    is_active = COALESCE($5, is_active),
                    updated_at = NOW()
                WHERE faq_id = $1
                RETURNING faq_id, question, answer, keywords, is_active, created_at, updated_at;
                """,
                int(faq_id),
                question,
                answer,
                normalized_keywords,
                is_active,
            )
        if row is None:
            raise ValueError("faq not found")
        return {
            "faq_id": int(row["faq_id"]),
            "question": str(row["question"]),
            "answer": str(row["answer"]),
            "keywords": [str(item) for item in (row["keywords"] or [])],
            "is_active": bool(row["is_active"]),
            "created_at": row["created_at"].isoformat(),
            "updated_at": row["updated_at"].isoformat(),
        }

    async def delete_faq(self, faq_id: int) -> None:
        await self._ensure_pool()
        assert self._pool is not None
        async with self._pool.acquire() as conn:
            row = await conn.fetchrow(
                """
                DELETE FROM faqs
                WHERE faq_id = $1
                RETURNING faq_id;
                """,
                int(faq_id),
            )
        if row is None:
            raise ValueError("faq not found")

    async def session_count(self) -> int:
        await self._ensure_pool()
        assert self._pool is not None
        async with self._pool.acquire() as conn:
            value = await conn.fetchval("SELECT COUNT(*) FROM sessions;")
        return int(value or 0)

    async def list_sessions(
        self,
        date_from: datetime | None = None,
        date_to: datetime | None = None,
        limit: int = 200,
    ) -> list[dict]:
        await self._ensure_pool()
        assert self._pool is not None
        bounded_limit = max(1, limit)
        async with self._pool.acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT session_id, visitor_name, recognized, started_at, ended_at, reason
                FROM sessions
                WHERE ($1::timestamptz IS NULL OR started_at >= $1)
                  AND ($2::timestamptz IS NULL OR started_at <= $2)
                ORDER BY started_at DESC
                LIMIT $3;
                """,
                date_from,
                date_to,
                bounded_limit,
            )
        return [
            {
                "session_id": row["session_id"],
                "visitor_name": row["visitor_name"],
                "recognized": bool(row["recognized"]),
                "started_at": row["started_at"].isoformat(),
                "ended_at": row["ended_at"].isoformat() if row["ended_at"] else None,
                "reason": row["reason"],
            }
            for row in rows
        ]

    async def add_document(
        self,
        name: str,
        source: str,
        mime_type: str,
        category: str | None = None,
        department: str | None = None,
        floor: str | None = None,
        tags: list[str] | None = None,
    ) -> int:
        await self._ensure_pool()
        assert self._pool is not None
        normalized_tags = [str(tag).strip() for tag in (tags or []) if str(tag).strip()]
        async with self._pool.acquire() as conn:
            row = await conn.fetchrow(
                """
                INSERT INTO knowledge_documents (
                    name, source, mime_type, total_chunks, category, department, floor, tags
                )
                VALUES ($1, $2, $3, 0, $4, $5, $6, $7::TEXT[])
                RETURNING doc_id;
                """,
                name,
                source,
                mime_type,
                category,
                department,
                floor,
                normalized_tags,
            )
            if row is None:
                raise RuntimeError("failed to insert knowledge document")
            return int(row["doc_id"])

    async def add_chunk(self, doc_id: int, chunk_index: int, content: str) -> int:
        await self._ensure_pool()
        assert self._pool is not None
        async with self._pool.acquire() as conn:
            async with conn.transaction():
                row = await conn.fetchrow(
                    """
                    INSERT INTO knowledge_chunks (doc_id, chunk_index, content)
                    VALUES ($1, $2, $3)
                    RETURNING chunk_id;
                    """,
                    doc_id, chunk_index, content,
                )
                await conn.execute(
                    "UPDATE knowledge_documents SET total_chunks = total_chunks + 1 WHERE doc_id = $1;",
                    doc_id,
                )
                if row is None:
                    raise RuntimeError("failed to insert knowledge chunk")
                return int(row["chunk_id"])

    async def list_chunks_without_embeddings(
        self,
        doc_id: int | None = None,
        limit: int = 200,
    ) -> list[tuple[int, str, str, int]]:
        await self._ensure_pool()
        assert self._pool is not None
        bounded_limit = max(1, limit)
        async with self._pool.acquire() as conn:
            try:
                rows = await conn.fetch(
                    """
                    SELECT kc.chunk_id, kd.name AS doc_name, kc.content, kc.chunk_index
                    FROM knowledge_chunks kc
                    JOIN knowledge_documents kd ON kd.doc_id = kc.doc_id
                    WHERE ($1::bigint IS NULL OR kc.doc_id = $1)
                                            AND (kc.embedding_dim IS NULL OR kc.embedding_dim <= 0)
                    ORDER BY kd.created_at DESC, kc.chunk_index ASC
                    LIMIT $2;
                    """,
                    doc_id,
                    bounded_limit,
                )
            except Exception:
                rows = await conn.fetch(
                    """
                    SELECT kc.chunk_id, kd.name AS doc_name, kc.content, kc.chunk_index
                    FROM knowledge_chunks kc
                    JOIN knowledge_documents kd ON kd.doc_id = kc.doc_id
                    WHERE ($1::bigint IS NULL OR kc.doc_id = $1)
                    ORDER BY kd.created_at DESC, kc.chunk_index ASC
                    LIMIT $2;
                    """,
                    doc_id,
                    bounded_limit,
                )
        return [
            (int(row["chunk_id"]), str(row["doc_name"]), str(row["content"]), int(row["chunk_index"]))
            for row in rows
        ]

    async def update_chunk_embedding(self, chunk_id: int, embedding: list[float]) -> None:
        await self._ensure_pool()
        assert self._pool is not None
        if not embedding:
            return
        vector_literal = "[" + ",".join(f"{float(v):.8f}" for v in embedding) + "]"
        embedding_array = [float(v) for v in embedding]
        async with self._pool.acquire() as conn:
            try:
                await conn.execute(
                    """
                    UPDATE knowledge_chunks
                    SET embedding = $2::vector,
                        embedding_arr = $3::float8[],
                        embedding_dim = $4
                    WHERE chunk_id = $1;
                    """,
                    chunk_id,
                    vector_literal,
                    embedding_array,
                    len(embedding),
                )
            except Exception:
                await conn.execute(
                    """
                    UPDATE knowledge_chunks
                    SET embedding_arr = $2::float8[],
                        embedding_dim = $3
                    WHERE chunk_id = $1;
                    """,
                    chunk_id,
                    embedding_array,
                    len(embedding),
                )

    async def search_chunks_by_embedding(
        self,
        query_embedding: list[float],
        top_k: int = 3,
    ) -> list[tuple[int, str, str, float]]:
        await self._ensure_pool()
        assert self._pool is not None
        if not query_embedding:
            return []
        vector_literal = "[" + ",".join(f"{float(v):.8f}" for v in query_embedding) + "]"
        bounded_limit = max(1, top_k)
        async with self._pool.acquire() as conn:
            try:
                rows = await conn.fetch(
                    """
                    SELECT
                        kc.chunk_id,
                        kd.name AS doc_name,
                        kc.content,
                        (1 - (kc.embedding <=> $1::vector))::FLOAT8 AS similarity
                    FROM knowledge_chunks kc
                    JOIN knowledge_documents kd ON kd.doc_id = kc.doc_id
                    WHERE kc.embedding IS NOT NULL
                    ORDER BY kc.embedding <=> $1::vector ASC
                    LIMIT $2;
                    """,
                    vector_literal,
                    bounded_limit,
                )
                return [
                    (int(row["chunk_id"]), str(row["doc_name"]), str(row["content"]), float(row["similarity"]))
                    for row in rows
                ]
            except Exception:
                rows = await conn.fetch(
                    """
                    SELECT
                        kc.chunk_id,
                        kd.name AS doc_name,
                        kc.content,
                        kc.embedding_arr
                    FROM knowledge_chunks kc
                    JOIN knowledge_documents kd ON kd.doc_id = kc.doc_id
                    WHERE kc.embedding_arr IS NOT NULL
                      AND kc.embedding_dim = $1
                    LIMIT 5000;
                    """,
                    len(query_embedding),
                )
        scored: list[tuple[int, str, str, float]] = []
        for row in rows:
            emb = row.get("embedding_arr")
            if not emb:
                continue
            sim = self._cosine_similarity(query_embedding, [float(v) for v in emb])
            if sim <= 0.0:
                continue
            scored.append(
                (int(row["chunk_id"]), str(row["doc_name"]), str(row["content"]), float(sim))
            )
        scored.sort(key=lambda item: item[3], reverse=True)
        return scored[:bounded_limit]

    async def list_documents(self) -> list[dict]:
        await self._ensure_pool()
        assert self._pool is not None
        async with self._pool.acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT
                    doc_id,
                    name,
                    source,
                    mime_type,
                    total_chunks,
                    created_at,
                    category,
                    department,
                    floor,
                    tags
                FROM knowledge_documents
                ORDER BY created_at DESC;
                """
            )
        return [
            {
                "doc_id": int(r["doc_id"]),
                "name": r["name"],
                "source": r["source"],
                "mime_type": r["mime_type"],
                "total_chunks": r["total_chunks"],
                "created_at": r["created_at"].isoformat(),
                "category": r["category"],
                "department": r["department"],
                "floor": r["floor"],
                "tags": [str(tag) for tag in (r["tags"] or [])],
            }
            for r in rows
        ]

    async def get_document_preview(self, doc_id: int, limit_chunks: int = 3) -> list[str]:
        await self._ensure_pool()
        assert self._pool is not None
        bounded_limit = max(1, limit_chunks)
        async with self._pool.acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT content
                FROM knowledge_chunks
                WHERE doc_id = $1
                ORDER BY chunk_index
                LIMIT $2;
                """,
                doc_id,
                bounded_limit,
            )
        return [str(row["content"]) for row in rows]

    async def delete_document(self, doc_id: int) -> None:
        await self._ensure_pool()
        assert self._pool is not None
        async with self._pool.acquire() as conn:
            await conn.execute("DELETE FROM knowledge_documents WHERE doc_id = $1;", doc_id)

    async def get_all_chunks(self) -> list[tuple[int, int, str, str, int]]:
        """Returns list of (chunk_id, doc_id, doc_name, content, chunk_index)."""
        await self._ensure_pool()
        assert self._pool is not None
        async with self._pool.acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT kc.chunk_id, kc.doc_id, kd.name AS doc_name, kc.content, kc.chunk_index
                FROM knowledge_chunks kc
                JOIN knowledge_documents kd ON kd.doc_id = kc.doc_id
                ORDER BY kd.created_at, kc.chunk_index;
                """
            )
        return [
            (int(r["chunk_id"]), int(r["doc_id"]), str(r["doc_name"]), str(r["content"]), int(r["chunk_index"]))
            for r in rows
        ]

    async def add_face_profile(
        self,
        profile_id: str,
        display_name: str,
        is_active: bool = True,
    ) -> dict:
        await self._ensure_pool()
        assert self._pool is not None
        async with self._pool.acquire() as conn:
            row = await conn.fetchrow(
                """
                INSERT INTO face_profiles (profile_id, display_name, is_active)
                VALUES ($1, $2, $3)
                ON CONFLICT (profile_id)
                DO UPDATE SET
                    display_name = EXCLUDED.display_name,
                    is_active = EXCLUDED.is_active,
                    updated_at = NOW()
                RETURNING profile_id, display_name, is_active, created_at, updated_at;
                """,
                profile_id,
                display_name,
                is_active,
            )
        assert row is not None
        return {
            "profile_id": row["profile_id"],
            "display_name": row["display_name"],
            "is_active": row["is_active"],
            "created_at": row["created_at"].isoformat(),
            "updated_at": row["updated_at"].isoformat(),
        }

    async def add_face_sample(
        self,
        sample_id: str,
        profile_id: str,
        file_path: str,
        image_sha256: str,
    ) -> dict:
        await self._ensure_pool()
        assert self._pool is not None
        async with self._pool.acquire() as conn:
            row = await conn.fetchrow(
                """
                INSERT INTO face_samples (sample_id, profile_id, file_path, image_sha256)
                VALUES ($1, $2, $3, $4)
                RETURNING sample_id, profile_id, file_path, image_sha256, created_at;
                """,
                sample_id,
                profile_id,
                file_path,
                image_sha256,
            )
            await conn.execute(
                "UPDATE face_profiles SET updated_at = NOW() WHERE profile_id = $1;",
                profile_id,
            )
        assert row is not None
        return {
            "sample_id": row["sample_id"],
            "profile_id": row["profile_id"],
            "file_path": row["file_path"],
            "image_sha256": row["image_sha256"],
            "created_at": row["created_at"].isoformat(),
        }

    async def list_face_profiles(self) -> list[dict]:
        await self._ensure_pool()
        assert self._pool is not None
        async with self._pool.acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT
                    fp.profile_id,
                    fp.display_name,
                    fp.is_active,
                    fp.created_at,
                    fp.updated_at,
                    COUNT(fs.sample_id)::INT AS sample_count
                FROM face_profiles fp
                LEFT JOIN face_samples fs ON fs.profile_id = fp.profile_id
                GROUP BY fp.profile_id
                ORDER BY fp.created_at DESC;
                """
            )
        return [
            {
                "profile_id": row["profile_id"],
                "display_name": row["display_name"],
                "is_active": row["is_active"],
                "created_at": row["created_at"].isoformat(),
                "updated_at": row["updated_at"].isoformat(),
                "sample_count": row["sample_count"],
            }
            for row in rows
        ]

    async def list_face_samples(self, profile_id: str | None = None) -> list[dict]:
        await self._ensure_pool()
        assert self._pool is not None
        async with self._pool.acquire() as conn:
            if profile_id is None:
                rows = await conn.fetch(
                    """
                    SELECT sample_id, profile_id, file_path, image_sha256, created_at
                    FROM face_samples
                    ORDER BY created_at DESC;
                    """
                )
            else:
                rows = await conn.fetch(
                    """
                    SELECT sample_id, profile_id, file_path, image_sha256, created_at
                    FROM face_samples
                    WHERE profile_id = $1
                    ORDER BY created_at DESC;
                    """,
                    profile_id,
                )
        return [
            {
                "sample_id": row["sample_id"],
                "profile_id": row["profile_id"],
                "file_path": row["file_path"],
                "image_sha256": row["image_sha256"],
                "created_at": row["created_at"].isoformat(),
            }
            for row in rows
        ]

    async def delete_face_profile(self, profile_id: str) -> None:
        await self._ensure_pool()
        assert self._pool is not None
        async with self._pool.acquire() as conn:
            row = await conn.fetchrow(
                """
                DELETE FROM face_profiles
                WHERE profile_id = $1
                RETURNING profile_id;
                """,
                profile_id,
            )
        if row is None:
            raise ValueError("face profile not found")

    async def update_face_profile_name(self, profile_id: str, display_name: str) -> dict:
        await self._ensure_pool()
        assert self._pool is not None
        async with self._pool.acquire() as conn:
            row = await conn.fetchrow(
                """
                UPDATE face_profiles
                SET display_name = $2, updated_at = NOW()
                WHERE profile_id = $1
                RETURNING profile_id, display_name, is_active, created_at, updated_at;
                """,
                profile_id,
                display_name,
            )
            count_row = await conn.fetchrow(
                "SELECT COUNT(*)::INT AS sample_count FROM face_samples WHERE profile_id = $1;",
                profile_id,
            )
        if row is None:
            raise ValueError("face profile not found")
        return {
            "profile_id": row["profile_id"],
            "display_name": row["display_name"],
            "is_active": row["is_active"],
            "created_at": row["created_at"].isoformat(),
            "updated_at": row["updated_at"].isoformat(),
            "sample_count": int(count_row["sample_count"]) if count_row else 0,
        }

    async def _ensure_pool(self) -> None:
        if self._pool is not None:
            return
        if asyncpg is None:
            raise RuntimeError("asyncpg package is required for PostgreSQL backend")
        self._pool = await asyncpg.create_pool(
            dsn=self.configured_database_url,
            min_size=self.pool_min_size,
            max_size=self.pool_max_size,
            timeout=self.connect_timeout_seconds,
        )

    async def _init_schema(self) -> None:
        await self._ensure_pool()
        assert self._pool is not None
        async with self._pool.acquire() as conn:
            async with conn.transaction():
                doc_id_type = await conn.fetchval(
                    """
                    SELECT data_type
                    FROM information_schema.columns
                    WHERE table_name='knowledge_documents' AND column_name='doc_id';
                    """
                )
                chunk_id_type = await conn.fetchval(
                    """
                    SELECT data_type
                    FROM information_schema.columns
                    WHERE table_name='knowledge_chunks' AND column_name='chunk_id';
                    """
                )
                if (doc_id_type and doc_id_type not in ("bigint", "integer")) or (
                    chunk_id_type and chunk_id_type not in ("bigint", "integer")
                ):
                    await conn.execute("DROP TABLE IF EXISTS knowledge_chunks;")
                    await conn.execute("DROP TABLE IF EXISTS knowledge_documents;")

                await conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS sessions (
                        session_id TEXT PRIMARY KEY,
                        visitor_name TEXT NOT NULL,
                        recognized BOOLEAN NOT NULL,
                        started_at TIMESTAMPTZ NOT NULL,
                        ended_at TIMESTAMPTZ NULL,
                        last_activity TIMESTAMPTZ NOT NULL,
                        reason TEXT NULL
                    );

                    CREATE TABLE IF NOT EXISTS messages (
                        message_id TEXT PRIMARY KEY,
                        session_id TEXT NOT NULL REFERENCES sessions(session_id) ON DELETE CASCADE,
                        role TEXT NOT NULL,
                        content TEXT NOT NULL,
                        created_at TIMESTAMPTZ NOT NULL
                    );

                    CREATE TABLE IF NOT EXISTS call_logs (
                        id BIGSERIAL PRIMARY KEY,
                        session_id TEXT NOT NULL REFERENCES sessions(session_id) ON DELETE CASCADE,
                        employee_name TEXT NOT NULL,
                        status TEXT NOT NULL,
                        detail TEXT NOT NULL,
                        created_at TIMESTAMPTZ NOT NULL
                    );

                    CREATE TABLE IF NOT EXISTS visit_requests (
                        request_id TEXT PRIMARY KEY,
                        session_id TEXT NOT NULL REFERENCES sessions(session_id) ON DELETE CASCADE,
                        employee_name TEXT NOT NULL,
                        department TEXT NULL,
                        appointment_status TEXT NULL,
                        visitor_name TEXT NOT NULL,
                        visitor_phone TEXT NOT NULL,
                        visitor_company TEXT NULL,
                        visit_purpose TEXT NOT NULL,
                        wa_status TEXT NOT NULL,
                        wa_detail TEXT NOT NULL,
                        created_at TIMESTAMPTZ NOT NULL
                    );

                    CREATE TABLE IF NOT EXISTS employees (
                        employee_id TEXT PRIMARY KEY,
                        display_name TEXT NOT NULL,
                        department TEXT NOT NULL,
                        whatsapp_number TEXT NOT NULL,
                        is_active BOOLEAN NOT NULL DEFAULT TRUE,
                        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                        updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                    );

                    CREATE TABLE IF NOT EXISTS faqs (
                        faq_id BIGSERIAL PRIMARY KEY,
                        question TEXT NOT NULL,
                        answer TEXT NOT NULL,
                        keywords TEXT[] NOT NULL DEFAULT ARRAY[]::TEXT[],
                        is_active BOOLEAN NOT NULL DEFAULT TRUE,
                        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                        updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                    );

                    CREATE INDEX IF NOT EXISTS idx_messages_session_created_at
                        ON messages(session_id, created_at);

                    CREATE INDEX IF NOT EXISTS idx_call_logs_session_created_at
                        ON call_logs(session_id, created_at);

                    CREATE INDEX IF NOT EXISTS idx_visit_requests_created_at
                        ON visit_requests(created_at DESC);

                    CREATE INDEX IF NOT EXISTS idx_visit_requests_session_created_at
                        ON visit_requests(session_id, created_at);

                    CREATE INDEX IF NOT EXISTS idx_faqs_active_updated
                        ON faqs(is_active, updated_at DESC);

                    CREATE TABLE IF NOT EXISTS knowledge_documents (
                        doc_id BIGSERIAL PRIMARY KEY,
                        name TEXT NOT NULL,
                        source TEXT NOT NULL DEFAULT '',
                        mime_type TEXT NOT NULL DEFAULT '',
                        total_chunks INTEGER NOT NULL DEFAULT 0,
                        category TEXT NULL,
                        department TEXT NULL,
                        floor TEXT NULL,
                        tags TEXT[] NOT NULL DEFAULT ARRAY[]::TEXT[],
                        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                    );

                    CREATE TABLE IF NOT EXISTS knowledge_chunks (
                        chunk_id BIGSERIAL PRIMARY KEY,
                        doc_id BIGINT NOT NULL REFERENCES knowledge_documents(doc_id) ON DELETE CASCADE,
                        chunk_index INTEGER NOT NULL,
                        content TEXT NOT NULL,
                        embedding_dim INTEGER NULL,
                        embedding_arr DOUBLE PRECISION[] NULL,
                        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                    );

                    CREATE INDEX IF NOT EXISTS idx_knowledge_chunks_doc
                        ON knowledge_chunks(doc_id);

                    CREATE TABLE IF NOT EXISTS face_profiles (
                        profile_id TEXT PRIMARY KEY,
                        display_name TEXT NOT NULL,
                        is_active BOOLEAN NOT NULL DEFAULT TRUE,
                        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                        updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                    );

                    CREATE TABLE IF NOT EXISTS face_samples (
                        sample_id TEXT PRIMARY KEY,
                        profile_id TEXT NOT NULL REFERENCES face_profiles(profile_id) ON DELETE CASCADE,
                        file_path TEXT NOT NULL,
                        image_sha256 TEXT NOT NULL,
                        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                    );

                    CREATE UNIQUE INDEX IF NOT EXISTS idx_face_samples_profile_hash
                        ON face_samples(profile_id, image_sha256);

                    CREATE INDEX IF NOT EXISTS idx_face_samples_profile
                        ON face_samples(profile_id);
                    """
                )

            # Best-effort pgvector setup. Keep startup resilient if DB role cannot create extension.
            try:
                await conn.execute(
                    """
                    ALTER TABLE faqs
                    ADD COLUMN IF NOT EXISTS keywords TEXT[] NOT NULL DEFAULT ARRAY[]::TEXT[];
                    """
                )
                await conn.execute(
                    """
                    ALTER TABLE faqs
                    ADD COLUMN IF NOT EXISTS is_active BOOLEAN NOT NULL DEFAULT TRUE;
                    """
                )
                await conn.execute(
                    """
                    ALTER TABLE faqs
                    ADD COLUMN IF NOT EXISTS updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW();
                    """
                )
                await conn.execute(
                    """
                    ALTER TABLE knowledge_documents
                    ADD COLUMN IF NOT EXISTS category TEXT;
                    """
                )
                await conn.execute(
                    """
                    ALTER TABLE knowledge_documents
                    ADD COLUMN IF NOT EXISTS department TEXT;
                    """
                )
                await conn.execute(
                    """
                    ALTER TABLE knowledge_documents
                    ADD COLUMN IF NOT EXISTS floor TEXT;
                    """
                )
                await conn.execute(
                    """
                    ALTER TABLE knowledge_documents
                    ADD COLUMN IF NOT EXISTS tags TEXT[] NOT NULL DEFAULT ARRAY[]::TEXT[];
                    """
                )
                await conn.execute(
                    """
                    ALTER TABLE knowledge_chunks
                    ADD COLUMN IF NOT EXISTS embedding_dim INTEGER;
                    """
                )
                await conn.execute(
                    """
                    ALTER TABLE knowledge_chunks
                    ADD COLUMN IF NOT EXISTS embedding_arr DOUBLE PRECISION[];
                    """
                )
                await conn.execute("CREATE EXTENSION IF NOT EXISTS vector;")
                await conn.execute(
                    """
                    ALTER TABLE knowledge_chunks
                    ADD COLUMN IF NOT EXISTS embedding vector;
                    """
                )
                await conn.execute(
                    """
                    CREATE INDEX IF NOT EXISTS idx_knowledge_chunks_embedding_hnsw
                    ON knowledge_chunks USING hnsw (embedding vector_cosine_ops);
                    """
                )
            except Exception:
                # Vector extension/index are optional at boot; health_check will report status.
                pass
