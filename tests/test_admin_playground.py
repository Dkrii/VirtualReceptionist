import asyncio

from app.config import Settings
from app.models import IntentOutput, IntentType
from app.orchestrator import VirtualReceptionistOrchestrator
from app.services.query_routing import QueryAnalysis


def test_playground_query_returns_routing_and_preview() -> None:
    settings = Settings(
        _env_file=None,
        database_backend="memory",
        embedding_enabled=False,
        redis_enabled=False,
        knowledge_retrieval_mode="bm25",
        knowledge_bm25_min_score=0.1,
    )
    orchestrator = VirtualReceptionistOrchestrator(settings=settings)
    orchestrator.knowledge.load_chunks(
        [
            (1, 1, "faq_lokasi", "Toilet berada di lobby utama dekat resepsionis.", 0),
            (2, 1, "faq_lokasi", "Kantin berada di lantai dua dekat ruang meeting.", 1),
        ]
    )

    result = asyncio.run(orchestrator.inspect_playground_query(query="Toilet di mana?"))

    assert result.intent_category == "ask_direction"
    assert result.company_query is True
    assert result.preview_response is not None
    assert "toilet" in result.preview_response.lower()


def test_hybrid_rrf_results_are_treated_as_relevant_in_playground(monkeypatch) -> None:
    settings = Settings(
        _env_file=None,
        database_backend="memory",
        embedding_enabled=False,
        redis_enabled=False,
        knowledge_retrieval_mode="hybrid",
        knowledge_bm25_min_score=0.1,
        knowledge_vector_min_similarity=0.2,
    )
    orchestrator = VirtualReceptionistOrchestrator(settings=settings)

    monkeypatch.setattr(
        orchestrator,
        "_analyze_query_routing",
        lambda **kwargs: QueryAnalysis(
            resolved_query="visi perusahaan apa",
            info_query=True,
            in_scope=True,
            intent_name="profile",
            intent_confidence=0.95,
            company_query=True,
            use_knowledge_direct=True,
            use_fallback=False,
            fallback_response=None,
            ask_clarification=False,
            clarification_response=None,
            forced_intent=None,
        ),
    )
    monkeypatch.setattr(orchestrator.knowledge, "lookup_faq_answer", lambda *args, **kwargs: None)

    async def fake_build_context(session_id: str, user_text: str):
        return (
            "[Dari knowledge base]\n- [profil_perusahaan] (bm25+vector:0.0320) Visi perusahaan adalah menjadi produsen sistem pengereman yang unggul.",
            [
                (
                    7,
                    "profil_perusahaan",
                    "Visi perusahaan adalah menjadi produsen sistem pengereman yang unggul.",
                    0.032,
                    "bm25+vector",
                )
            ],
        )

    monkeypatch.setattr(orchestrator, "build_knowledge_context", fake_build_context)

    result = asyncio.run(orchestrator.inspect_playground_query(query="Visi perusahaan apa?"))

    assert result.retrieval_results
    assert result.knowledge_context is not None
    assert result.preview_response is not None
    assert "visi perusahaan" in result.preview_response.lower()


def test_reload_knowledge_chunks_clears_fastpath_and_llm_cache() -> None:
    async def scenario() -> None:
        settings = Settings(
            _env_file=None,
            database_backend="memory",
            embedding_enabled=False,
            redis_enabled=False,
        )
        orchestrator = VirtualReceptionistOrchestrator(settings=settings)
        await orchestrator.boot()
        try:
            cache_key = orchestrator.fast_path.normalize("toilet dimana")
            orchestrator.fast_path.set_l1(
                key=cache_key,
                response="Jawaban lama",
                intent=IntentType.REQUEST_GENERAL_INFO.value,
            )
            orchestrator.fast_path.set_retrieval(
                key=cache_key,
                context="[Dari knowledge base]",
                rows=[(1, "faq", "Toilet di lobby", 2.1, "bm25")],
            )
            llm_key = orchestrator.llm._cache.normalize("visi perusahaan")
            orchestrator.llm._cache.set(
                llm_key,
                IntentOutput(
                    response="Cache lama",
                    intent=IntentType.REQUEST_GENERAL_INFO,
                    target_employee=None,
                ),
            )

            await orchestrator.reload_knowledge_chunks()

            assert orchestrator.fast_path.get_l1(cache_key) is None
            assert orchestrator.fast_path.get_retrieval(cache_key) is None
            assert orchestrator.llm._cache.get(llm_key) is None
        finally:
            await orchestrator.shutdown()

    asyncio.run(scenario())
