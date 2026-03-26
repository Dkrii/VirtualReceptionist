from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any


@dataclass(slots=True)
class RuntimeEvent:
    timestamp: datetime
    event_type: str
    name: str
    session_id: str | None = None
    status: str | None = None
    latency_ms: float | None = None
    detail: str | None = None


class RuntimeObservabilityService:
    def __init__(self, *, max_events: int = 1000) -> None:
        self._events: deque[RuntimeEvent] = deque(maxlen=max(100, int(max_events)))

    def record_intent(
        self,
        *,
        session_id: str | None,
        category: str,
        confidence: float,
        primary_entity: str | None = None,
        query_text: str | None = None,
    ) -> None:
        details: list[str] = [f"confidence={confidence:.2f}"]
        if primary_entity:
            details.append(f"entity={primary_entity}")
        if query_text:
            compact_query = " ".join(str(query_text).split())
            if compact_query:
                details.append(f"query={compact_query[:120]}")
        self._record(
            event_type="intent",
            name=category or "unknown",
            session_id=session_id,
            detail=" | ".join(details),
        )

    def record_retrieval(
        self,
        *,
        session_id: str | None,
        method: str,
        hits: int,
        top_score: float | None = None,
        latency_ms: float | None = None,
        detail: str | None = None,
    ) -> None:
        pieces: list[str] = [f"hits={max(0, int(hits))}"]
        if top_score is not None:
            pieces.append(f"top_score={float(top_score):.4f}")
        if detail:
            pieces.append(detail)
        self._record(
            event_type="retrieval",
            name=(method or "none").strip() or "none",
            session_id=session_id,
            latency_ms=latency_ms,
            detail=" | ".join(pieces),
        )

    def record_action(
        self,
        *,
        session_id: str | None,
        name: str,
        status: str,
        detail: str | None = None,
    ) -> None:
        self._record(
            event_type="action",
            name=(name or "action").strip() or "action",
            session_id=session_id,
            status=(status or "unknown").strip() or "unknown",
            detail=detail,
        )

    def snapshot(self, *, last_seconds: int = 3600, recent_limit: int = 20) -> dict[str, Any]:
        window_seconds = max(60, int(last_seconds))
        recent_cap = max(1, int(recent_limit))
        cutoff = datetime.now(timezone.utc) - timedelta(seconds=window_seconds)
        window_events = [event for event in self._events if event.timestamp >= cutoff]
        recent_events = list(reversed(window_events[-recent_cap:]))

        intent_counts = Counter(event.name for event in window_events if event.event_type == "intent")
        retrieval_counts = Counter(event.name for event in window_events if event.event_type == "retrieval")
        action_status_counts = Counter(
            event.status or "unknown" for event in window_events if event.event_type == "action"
        )

        return {
            "intents_last_hour": self._serialize_counter(intent_counts),
            "retrieval_methods_last_hour": self._serialize_counter(retrieval_counts),
            "action_statuses_last_hour": self._serialize_counter(action_status_counts),
            "recent_events": [
                {
                    "timestamp": event.timestamp.isoformat(),
                    "event_type": event.event_type,
                    "session_id": event.session_id,
                    "name": event.name,
                    "status": event.status,
                    "latency_ms": round(float(event.latency_ms), 2) if event.latency_ms is not None else None,
                    "detail": event.detail,
                }
                for event in recent_events
            ],
        }

    def _record(
        self,
        *,
        event_type: str,
        name: str,
        session_id: str | None = None,
        status: str | None = None,
        latency_ms: float | None = None,
        detail: str | None = None,
    ) -> None:
        self._events.append(
            RuntimeEvent(
                timestamp=datetime.now(timezone.utc),
                event_type=event_type,
                name=name,
                session_id=session_id,
                status=status,
                latency_ms=latency_ms,
                detail=detail,
            )
        )

    @staticmethod
    def _serialize_counter(counter: Counter[str]) -> list[dict[str, int | str]]:
        return [
            {"name": name, "count": count}
            for name, count in counter.most_common()
        ]
