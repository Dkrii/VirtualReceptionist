from app.services.observability import RuntimeObservabilityService


def test_observability_snapshot_groups_events() -> None:
    service = RuntimeObservabilityService(max_events=50)

    service.record_intent(
        session_id="session-1",
        category="ask_direction",
        confidence=0.91,
        primary_entity="toilet",
        query_text="toilet di mana",
    )
    service.record_retrieval(
        session_id="session-1",
        method="bm25+vector",
        hits=2,
        top_score=0.88,
        latency_ms=42.5,
    )
    service.record_action(
        session_id="session-1",
        name="contact_employee",
        status="queued",
        detail="employee=Pak Budi",
    )

    snapshot = service.snapshot(last_seconds=3600, recent_limit=10)

    assert snapshot["intents_last_hour"][0]["name"] == "ask_direction"
    assert snapshot["retrieval_methods_last_hour"][0]["name"] == "bm25+vector"
    assert snapshot["action_statuses_last_hour"][0]["name"] == "queued"
    assert len(snapshot["recent_events"]) == 3
