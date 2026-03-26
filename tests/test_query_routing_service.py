from app.models import IntentType
from app.services.intent import IntentClassifierService
from app.services.knowledge import KnowledgeBaseService
from app.services.memory import ConversationMemoryManager
from app.services.query_routing import QueryRoutingService


def build_service() -> tuple[QueryRoutingService, ConversationMemoryManager]:
    knowledge = KnowledgeBaseService(
        company_name="PT AKEBONO BRAKE ASTRA INDONESIA",
        bm25_min_score=0.5,
    )
    memory = ConversationMemoryManager(memory_turns=5)
    service = QueryRoutingService(
        knowledge=knowledge,
        intent_classifier=IntentClassifierService(),
        memory=memory,
        knowledge_intent_confidence_threshold=0.6,
    )
    return service, memory


def test_follow_up_location_uses_memory_context() -> None:
    service, memory = build_service()
    memory.advance_turn("session-1")
    memory.update_context(
        "session-1",
        new_entities=["toilet"],
        location="lobi utama",
        last_topic="facility_location",
        current_turn=1,
    )

    analysis = service.analyze(
        session_id="session-1",
        user_text="sebelah mana",
        query_text="sebelah mana",
        force_llm=False,
        needs_live_search=lambda _text: False,
    )

    assert analysis.forced_intent == IntentType.FOLLOW_UP_LOCATION
    assert "toilet" in analysis.resolved_query
    assert analysis.ask_clarification is False


def test_ambiguous_query_requests_clarification() -> None:
    service, _ = build_service()

    analysis = service.analyze(
        session_id="session-2",
        user_text="info",
        query_text="info",
        force_llm=False,
        needs_live_search=lambda _text: False,
    )

    assert analysis.ask_clarification is True
    assert analysis.clarification_response is not None


def test_direction_query_routes_to_direct_knowledge() -> None:
    service, _ = build_service()

    analysis = service.analyze(
        session_id="session-3",
        user_text="toilet di mana",
        query_text="toilet di mana",
        force_llm=False,
        needs_live_search=lambda _text: False,
    )

    assert analysis.company_query is True
    assert analysis.use_knowledge_direct is True


def test_vague_followup_prefers_primary_entity_over_answer_side_entities() -> None:
    service, memory = build_service()
    memory.advance_turn("session-4")
    memory.update_context(
        "session-4",
        new_entities=["toilet", "lobby", "resepsionis"],
        location="lobby utama",
        last_topic="facility_location",
        current_turn=1,
    )

    analysis = service.analyze(
        session_id="session-4",
        user_text="dimana itu",
        query_text="dimana itu",
        force_llm=False,
        needs_live_search=lambda _text: False,
    )

    assert analysis.ask_clarification is False
    assert analysis.forced_intent == IntentType.FOLLOW_UP_LOCATION
    assert "toilet" in analysis.resolved_query
