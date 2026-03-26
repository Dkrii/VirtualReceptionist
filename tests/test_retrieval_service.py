import asyncio

from app.config import Settings
from app.services.cache import RedisCacheService
from app.services.fast_path import FastPathService
from app.services.knowledge import KnowledgeBaseService
from app.services.retrieval import KnowledgeRetrievalService


class FakeEmbeddingService:
    def __init__(self, vector: list[float]) -> None:
        self.vector = vector
        self.calls = 0

    async def embed_text(self, text: str) -> list[float]:
        self.calls += 1
        return list(self.vector)


class FakeDatabaseService:
    def __init__(self, vector_rows: list[tuple[int, str, str, float]]) -> None:
        self.vector_rows = vector_rows
        self.calls = 0

    async def search_chunks_by_embedding(
        self,
        query_embedding: list[float],
        top_k: int = 3,
    ) -> list[tuple[int, str, str, float]]:
        self.calls += 1
        return self.vector_rows[:top_k]


def build_service(
    *,
    vector_rows: list[tuple[int, str, str, float]] | None = None,
) -> tuple[KnowledgeRetrievalService, FakeEmbeddingService, FakeDatabaseService]:
    settings = Settings(_env_file=None)
    settings.embedding_enabled = True
    settings.redis_enabled = False
    settings.fastpath_enabled = True
    settings.knowledge_retrieval_mode = "hybrid"
    settings.knowledge_vector_top_k = 4
    settings.knowledge_vector_min_similarity = 0.2
    settings.knowledge_context_max_chunks = 3
    settings.redis_default_ttl_seconds = 300

    knowledge = KnowledgeBaseService(
        company_name="PT AKEBONO BRAKE ASTRA INDONESIA",
        bm25_min_score=0.1,
    )
    knowledge.load_chunks(
        [
            (1, 1, "faq_lokasi", "Toilet berada di lobby utama dekat resepsionis.", 0),
            (2, 1, "faq_lokasi", "Kantin berada di lantai dua dekat ruang meeting.", 1),
        ]
    )

    embedding = FakeEmbeddingService([0.9, 0.1, 0.0])
    db = FakeDatabaseService(
        vector_rows=vector_rows
        or [
            (2, "faq_lokasi", "Kantin berada di lantai dua dekat ruang meeting.", 0.91),
        ]
    )
    cache = RedisCacheService(enabled=False)
    fast_path = FastPathService()
    service = KnowledgeRetrievalService(
        settings=settings,
        knowledge=knowledge,
        embedding=embedding,
        db=db,
        cache=cache,
        fast_path=fast_path,
        is_followup_query=lambda text: "mana" in text.lower(),
    )
    return service, embedding, db


def test_hybrid_search_merges_bm25_and_vector_results() -> None:
    service, _, _ = build_service()

    rows = asyncio.run(service.search("toilet lobby", top_k=2))

    chunk_ids = {row[0] for row in rows}
    assert 1 in chunk_ids
    assert 2 in chunk_ids


def test_search_results_are_cached() -> None:
    service, embedding, db = build_service()

    first = asyncio.run(service.search("toilet lobby", top_k=2))
    second = asyncio.run(service.search("toilet lobby", top_k=2))

    assert first == second
    assert embedding.calls == 1
    assert db.calls == 1


def test_build_context_formats_knowledge_response() -> None:
    service, _, _ = build_service()

    context, rows = asyncio.run(service.build_context("session-1", "toilet lobby"))

    assert rows
    assert context is not None
    assert context.startswith("[Dari knowledge base]")
    assert "faq_lokasi" in context
