import asyncio

from app.config import Settings
from app.orchestrator import VirtualReceptionistOrchestrator
from app.services.knowledge import KnowledgeBaseService


def test_lookup_faq_answer_prefers_admin_faq_entries() -> None:
    knowledge = KnowledgeBaseService(company_name="PT Test", bm25_min_score=0.1)
    knowledge.load_faq_entries(
        [
            {
                "faq_id": 1,
                "question": "Apakah tersedia WiFi untuk tamu?",
                "answer": "Ya, WiFi tamu tersedia di lobby utama.",
                "keywords": ["wifi", "internet", "tamu", "lobby"],
            }
        ]
    )

    answer = knowledge.lookup_faq_answer("wifi tamu tersedia dimana?")

    assert answer is not None
    assert "wifi tamu" in answer.lower()


def test_lookup_faq_answer_still_supports_legacy_chunk_qa_pairs() -> None:
    knowledge = KnowledgeBaseService(company_name="PT Test", bm25_min_score=0.1)
    knowledge.load_chunks(
        [
            (
                1,
                1,
                "faq_lama",
                "Tanya: Toilet di mana?\nJawab: Toilet berada di lobby utama dekat resepsionis.",
                0,
            )
        ]
    )

    answer = knowledge.lookup_faq_answer("toilet di mana")

    assert answer is not None
    assert "toilet berada di lobby utama" in answer.lower()


def test_lookup_faq_answer_prioritizes_matching_entity_over_generic_location_terms() -> None:
    knowledge = KnowledgeBaseService(company_name="PT Test", bm25_min_score=0.1)
    knowledge.load_faq_entries(
        [
            {
                "faq_id": 1,
                "question": "toilet di mana",
                "answer": "Toilet berada di lobby utama.",
                "keywords": ["toilet", "wc", "restroom"],
            },
            {
                "faq_id": 2,
                "question": "kantin di mana",
                "answer": "Kantin berada di lantai 2 dekat meeting room.",
                "keywords": ["kantin", "tempat makan", "makan siang"],
            },
            {
                "faq_id": 3,
                "question": "musala di mana",
                "answer": "Musala berada di sisi barat lantai 2.",
                "keywords": ["musala", "mushola", "tempat sholat"],
            },
        ]
    )

    answer = knowledge.lookup_faq_answer("dimana toilet")

    assert answer is not None
    assert "toilet" in answer.lower()


def test_lookup_faq_answer_normalizes_entity_synonyms() -> None:
    knowledge = KnowledgeBaseService(company_name="PT Test", bm25_min_score=0.1)
    knowledge.load_faq_entries(
        [
            {
                "faq_id": 1,
                "question": "musala di mana",
                "answer": "Musala berada di sisi barat lantai 2.",
                "keywords": ["musala", "mushola", "tempat sholat"],
            },
            {
                "faq_id": 2,
                "question": "toilet di mana",
                "answer": "Toilet berada di lobby utama.",
                "keywords": ["toilet", "wc", "restroom"],
            },
        ]
    )

    mushola_answer = knowledge.lookup_faq_answer("dimana mushola")
    wc_answer = knowledge.lookup_faq_answer("wc dimana")

    assert mushola_answer is not None
    assert "musala" in mushola_answer.lower()
    assert wc_answer is not None
    assert "toilet" in wc_answer.lower()


def test_lookup_chunk_qa_answer_prioritizes_matching_entity() -> None:
    knowledge = KnowledgeBaseService(company_name="PT Test", bm25_min_score=0.1)
    knowledge.load_chunks(
        [
            (
                1,
                1,
                "faq_lama",
                (
                    "Tanya: Toilet di mana?\n"
                    "Jawab: Toilet berada di lobby utama dekat resepsionis.\n"
                    "Tanya: Musala di mana?\n"
                    "Jawab: Musala berada di sisi barat lantai 2.\n"
                ),
                0,
            )
        ]
    )

    answer = knowledge.lookup_faq_answer("dimana toilet")

    assert answer is not None
    assert "toilet berada di lobby utama" in answer.lower()


def test_reload_knowledge_chunks_loads_only_active_faq_entries() -> None:
    async def scenario() -> None:
        settings = Settings(
            _env_file=None,
            database_backend="memory",
            embedding_enabled=False,
            redis_enabled=False,
        )
        orchestrator = VirtualReceptionistOrchestrator(settings=settings)
        await orchestrator.db.add_faq(
            question="Jam operasional kantor berapa?",
            answer="Jam operasional kantor adalah 08.00 sampai 17.00.",
            keywords=["jam", "operasional", "kantor"],
            is_active=True,
        )
        await orchestrator.db.add_faq(
            question="Ini FAQ nonaktif",
            answer="Jawaban nonaktif seharusnya tidak dipakai.",
            keywords=["nonaktif"],
            is_active=False,
        )

        await orchestrator.reload_knowledge_chunks()

        answer = orchestrator.knowledge.lookup_faq_answer("jam operasional kantor")
        assert answer is not None
        assert "08.00 sampai 17.00" in answer

        inactive_answer = orchestrator.knowledge.lookup_faq_answer("faq nonaktif")
        assert inactive_answer is None

        await orchestrator.shutdown()

    asyncio.run(scenario())
