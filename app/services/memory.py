"""
app/services/memory.py
──────────────────────
Conversation Memory Manager — mengelola context per sesi di luar orchestrator.

Menyimpan:
    - entities  : list entitas yang disebutkan user (toilet, HR, dll)
    - entity    : entitas utama (first entity)
    - location  : lokasi terakhir yang disebutkan (lantai 2, lobi, dll)
    - last_intent  : intent terakhir (string dari IntentType)
    - last_topic   : topik terakhir yang dibahas
    - turn_index   : nomor turn percakapan
    - last_turn    : turn terakhir di mana context di-update
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any


@dataclass
class ConversationContext:
    """Snapshot context satu sesi percakapan."""
    session_id: str
    turn_index: int = 0
    last_turn: int = 0
    entities: list[str] = field(default_factory=list)
    entity: str | None = None           # primary entity
    location: str | None = None
    last_intent: str | None = None
    last_topic: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "turn_index": self.turn_index,
            "last_turn": self.last_turn,
            "entities": self.entities,
            "entity": self.entity,
            "location": self.location,
            "last_intent": self.last_intent,
            "last_topic": self.last_topic,
        }


class ConversationMemoryManager:
    """
    Manages per-session conversation context.

    Menggantikan `_session_contexts` dict di orchestrator.
    Thread-safe untuk single-process asyncio setup.
    """

    DEFAULT_MEMORY_TURNS: int = 5
    MAX_ENTITIES: int = 5

    def __init__(self, memory_turns: int = DEFAULT_MEMORY_TURNS) -> None:
        self._memory_turns = max(3, min(10, memory_turns))
        self._contexts: dict[str, ConversationContext] = {}

    # ── Public API ─────────────────────────────────────────────────────────────

    def get_context(self, session_id: str) -> ConversationContext:
        """Ambil atau buat context untuk session_id."""
        if session_id not in self._contexts:
            self._contexts[session_id] = ConversationContext(session_id=session_id)
        return self._contexts[session_id]

    def get_context_dict(self, session_id: str) -> dict[str, Any]:
        """Shortcut untuk interoperabilitas dengan kode yang expect dict."""
        return self.get_context(session_id).to_dict()

    def advance_turn(self, session_id: str) -> int:
        """Increment turn_index, return nilai baru."""
        ctx = self.get_context(session_id)
        ctx.turn_index += 1
        return ctx.turn_index

    def update_context(
        self,
        session_id: str,
        *,
        new_entities: list[str] | None = None,
        location: str | None = None,
        last_intent: str | None = None,
        last_topic: str | None = None,
        current_turn: int | None = None,
    ) -> None:
        """Update context fields. Hanya field yang di-pass yang diubah."""
        ctx = self.get_context(session_id)

        # Merge entities (dedupe, capped)
        if new_entities:
            merged: list[str] = []
            seen: set[str] = set()
            for ent in (new_entities + ctx.entities):
                norm = ent.strip().lower()
                if norm and norm not in seen:
                    seen.add(norm)
                    merged.append(ent.strip().lower())
            ctx.entities = merged[: self.MAX_ENTITIES]
            ctx.entity = ctx.entities[0] if ctx.entities else None

        if location is not None:
            ctx.location = location

        if last_intent is not None:
            ctx.last_intent = last_intent

        if last_topic is not None:
            ctx.last_topic = last_topic.strip().lower()

        turn = current_turn if current_turn is not None else ctx.turn_index
        if turn > 0:
            ctx.last_turn = turn

    def prune_old_context(self, session_id: str, current_turn: int) -> None:
        """Hapus entities/entity/location/topic jika sudah N turn tidak ada update."""
        ctx = self.get_context(session_id)
        if ctx.last_turn <= 0:
            return
        if (current_turn - ctx.last_turn) < self._memory_turns:
            return
        ctx.entities = []
        ctx.entity = None
        ctx.location = None
        ctx.last_intent = None
        ctx.last_topic = None

    def clear_context(self, session_id: str) -> None:
        """Hapus context untuk session (dipanggil saat sesi berakhir)."""
        self._contexts.pop(session_id, None)

    def get_entities(self, session_id: str) -> list[str]:
        return self.get_context(session_id).entities

    def get_primary_entity(self, session_id: str) -> str | None:
        return self.get_context(session_id).entity

    def get_location(self, session_id: str) -> str | None:
        return self.get_context(session_id).location

    def get_turn_index(self, session_id: str) -> int:
        return self.get_context(session_id).turn_index

    # ── Backward-compat helpers (untuk migrating orchestrator dict-access) ──

    def set_raw(self, session_id: str, key: str, value: Any) -> None:
        """Generic setter for backward-compat with old dict `context[key] = val`."""
        ctx = self.get_context(session_id)
        if hasattr(ctx, key):
            setattr(ctx, key, value)

    def get_raw(self, session_id: str, key: str, default: Any = None) -> Any:
        """Generic getter for backward-compat with old dict `context.get(key)`."""
        ctx = self.get_context(session_id)
        return getattr(ctx, key, default)

    # ── Utility ────────────────────────────────────────────────────────────────

    def extract_location_from_text(self, text: str) -> str | None:
        """Ekstrak lokasi (lantai, lobi, dll) dari teks untuk disimpan ke context."""
        lowered = (text or "").lower()
        if not lowered:
            return None

        # lantai N / lantai 2A
        match = re.search(r"lantai\s*\d+[a-z]?", lowered)
        if match:
            return match.group(0).strip()

        # lobi X
        match = re.search(r"lobi\s+[a-z0-9]+", lowered)
        if match:
            return match.group(0).strip()

        # di/dekat/sisi/area ... (ambil frasa pendek)
        match = re.search(r"(?:di|dekat|sisi|area)\s+([^.,;\n]{3,60})", lowered)
        if match:
            candidate = match.group(1).strip()
            candidate = re.sub(r"\b(utama|terdekat|saja)\b", "", candidate).strip()
            return candidate or None

        return None

    @staticmethod
    def dedupe_entities(entities: list[str]) -> list[str]:
        """Deduplicate entity list, preserve order."""
        unique: list[str] = []
        seen: set[str] = set()
        for ent in entities:
            norm = ent.strip().lower()
            if not norm or norm in seen:
                continue
            seen.add(norm)
            unique.append(norm)
        return unique

    def join_entities_for_prompt(self, session_id: str) -> str:
        """Format entities sebagai string natural untuk prompt."""
        entities = self.get_entities(session_id)
        cleaned = [e.strip() for e in entities if e.strip()]
        if not cleaned:
            return ""
        if len(cleaned) == 1:
            return cleaned[0]
        if len(cleaned) == 2:
            return f"{cleaned[0]} dan {cleaned[1]}"
        return f"{', '.join(cleaned[:-1])}, dan {cleaned[-1]}"
