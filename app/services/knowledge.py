from __future__ import annotations

import re
from dataclasses import dataclass

try:
    from rank_bm25 import BM25Plus as _BM25Plus

    _HAS_BM25 = True
except ImportError:
    _BM25Plus = None  # type: ignore
    _HAS_BM25 = False


@dataclass
class QueryScopeAssessment:
    in_scope: bool
    intent: str | None
    confidence: float
    intent_supported: bool


_SYNONYM_GROUPS: tuple[frozenset[str], ...] = (
    frozenset({"jam", "pukul", "waktu", "kapan", "saat"}),
    frozenset({"alamat", "lokasi", "dimana", "di", "mana", "tempat", "letak"}),
    frozenset({"telepon", "phone", "telp", "nomor", "hubungi", "kontak", "contact"}),
    frozenset({"produk", "barang", "dibuat", "memproduksi", "manufacture", "hasilkan"}),
    frozenset({"perusahaan", "company", "kantor", "pt", "abi", "akebono"}),
    frozenset({"syarat", "perlu", "wajib", "harus", "bawa", "dokumen", "identitas", "ktp"}),
    frozenset({"safety", "keselamatan", "aman", "apd", "helm", "prosedur", "k3"}),
    frozenset({"kunjungan", "visit", "tamu", "check", "in", "masuk"}),
    frozenset({"buka", "tutup", "operasional", "beroperasi", "jam", "kerja", "office", "hour"}),
)

_SYNONYM_LOOKUP: dict[str, frozenset[str]] = {}
for _group in _SYNONYM_GROUPS:
    for _token in _group:
        _SYNONYM_LOOKUP[_token] = _group



_INTENT_GROUP_TERMS: dict[str, frozenset[str]] = {
    # Recommended company intent groups (router-friendly labels)
    "facility_location": frozenset({
        "toilet", "wc", "kamar", "kecil", "parkir", "parking", "mushola", "musala",
        "kantin", "wifi", "fasilitas", "lobi", "lobby", "resepsionis", "security", "satpam",
    }),
    "employee_search": frozenset({"pegawai", "karyawan", "staff", "staf", "orang", "pak", "bu", "bapak", "ibu"}),
    "department_location": frozenset({
        "departemen", "department", "divisi", "bagian", "unit", "hr", "hrd", "keuangan", "finance",
        "it", "hse", "qc", "qa", "produksi", "logistik", "purchasing", "marketing", "engineering",
    }),
    "meeting_room": frozenset({"meeting", "rapat", "conference", "konferensi"}),
    "operational_hours": frozenset({"jam", "pukul", "buka", "tutup", "operasional", "waktu", "kapan"}),
    # Legacy/extended groups (kept for broader coverage)
    "location": frozenset({"dimana", "di", "mana", "lokasi", "alamat", "kawasan", "berada", "letak", "where"}),
    "facility": frozenset({"toilet", "wc", "kamar", "kecil", "parkir", "parking", "mushola", "kantin", "wifi", "fasilitas"}),
    "hours": frozenset({"jam", "pukul", "buka", "tutup", "operasional", "waktu", "kapan"}),
    "profile": frozenset({
        "profil", "tentang", "sejarah", "history", "berdiri", "didirikan", "perusahaan", "company",
        "karir", "career", "lowongan", "melamar", "rekrutmen", "magang",
    }),
    "visit": frozenset({"kunjungan", "visit", "check", "in", "registrasi", "masuk", "tamu", "dokumen", "syarat", "janji", "appointment", "resepsionis"}),
    "contact": frozenset({"kontak", "contact", "telepon", "nomor", "hubungi", "phone", "call"}),
    "safety": frozenset({"safety", "keselamatan", "k3", "apd", "helm", "prosedur"}),
    "products": frozenset({"produk", "product", "rem", "brake", "manufaktur", "otomotif"}),
}

_ENTITY_TERMS: frozenset[str] = frozenset(
    {
        "toilet", "wc", "mushola", "musala", "kantin", "parkir", "wifi", "lobi", "lobby",
        "resepsionis", "security", "satpam", "meeting", "rapat", "conference",
        "departemen", "department", "divisi", "bagian", "unit", "hr", "hrd", "keuangan",
        "finance", "it", "hse", "qc", "qa", "produksi", "logistik", "purchasing", "marketing",
        "engineering", "lift", "tamu", "visitor",
    }
)

_GREETING_TERMS: frozenset[str] = frozenset(
    {"halo", "hallo", "hai", "hi", "hello", "pagi", "siang", "sore", "malam"}
)

_OUT_OF_SCOPE_TERMS: frozenset[str] = frozenset(
    {
        "politik",
        "agama",
        "ramalan",
        "zodiak",
        "horoskop",
        "judi",
        "parlay",
    }
)

_COMMON_SUFFIXES: tuple[str, ...] = (
    "nya",
    "lah",
    "kah",
    "pun",
    "ku",
    "mu",
    "an",
    "kan",
    "i",
)

_TOKEN_CANONICAL_MAP: dict[str, str] = {
    "mushola": "musala",
    "musolla": "musala",
    "musholla": "musala",
    "musolah": "musala",
    "wc": "toilet",
    "restroom": "toilet",
    "kamar": "toilet",
    "kecil": "toilet",
}

_FAQ_GENERIC_TOKENS: frozenset[str] = frozenset(
    {
        "di",
        "mana",
        "dimana",
        "lokasi",
        "alamat",
        "tempat",
        "letak",
        "arah",
        "berada",
        "apa",
        "apakah",
        "bagaimana",
        "berapa",
        "kapan",
        "yang",
        "dan",
        "atau",
        "untuk",
        "dengan",
        "tolong",
        "mohon",
        "bisa",
        "boleh",
        "ini",
        "itu",
    }
)


class KnowledgeBaseService:
    def __init__(
        self,
        company_name: str,
        bm25_min_score: float = 1.8,
    ) -> None:
        self.company_name = company_name
        self.bm25_min_score = max(0.0, bm25_min_score)

        # (chunk_id, doc_id, doc_name, content, chunk_index)
        self._doc_chunks: list[tuple[int, int, str, str, int]] = []
        self._chunk_lookup: dict[tuple[int, int], tuple[str, str]] = {}
        self._bm25_index = None
        self._faq_entries: list[dict[str, object]] = []

        self._info_triggers = {
            "jam",
            "operasional",
            "buka",
            "tutup",
            "alamat",
            "lokasi",
            "dimana",
            "parkir",
            "dokumen",
            "syarat",
            "janji",
            "appointment",
            "kunjungan",
            "visit",
            "registrasi",
            "resepsionis",
            "prosedur",
            "safety",
            "keselamatan",
            "apd",
            "k3",
            "company",
            "perusahaan",
            "profil",
            "sejarah",
            "history",
            "berdiri",
            "produk",
            "product",
            "rem",
            "brake",
            "manufaktur",
            "otomotif",
            "pelanggan",
            "customer",
            "kontak",
            "contact",
            "telepon",
            "phone",
            "fasilitas",
            "toilet",
            "musala",
            "wifi",
            "parkir",
            "karir",
            "career",
            "lowongan",
            "direksi",
            "komisaris",
        }

        self._domain_terms = frozenset(
            set(self._info_triggers).union(_GREETING_TERMS).union(
                {
                    "meeting",
                    "ruang",
                    "hr",
                    "departemen",
                    "department",
                    "keamanan",
                    "security",
                    "toilet",
                    "wc",
                    "restroom",
                    "kamar",
                    "kecil",
                    "visitor",
                    "tamu",
                }
            )
        )

    async def health_check(self) -> tuple[bool, str]:
        bm25_info = (
            " (BM25+ ready)"
            if self._bm25_index is not None
            else (" (BM25+ unavailable)" if not _HAS_BM25 else "")
        )
        if not self._doc_chunks:
            return False, f"knowledge base empty (0 doc chunks{bm25_info})"
        return True, f"knowledge base loaded ({len(self._doc_chunks)} doc chunks{bm25_info})"

    def build_context(
        self,
        user_text: str,
        max_items: int = 3,
        min_confidence: float | None = None,
        include_chunks: bool = True,
        vector_results: list[tuple[int, str, str, float]] | None = None,
    ) -> str | None:
        """Build knowledge context string.

        Args:
            vector_results: Optional pgvector search results
                            [(chunk_id, doc_name, content, similarity), ...].
                            When provided, merged with BM25 via RRF.
        """
        if not include_chunks:
            return None
        chunk_ctx = self._chunks_as_context(
            user_text,
            min_confidence=min_confidence,
            vector_results=vector_results,
        )
        if not chunk_ctx:
            return None
        return "[Dari dokumen]\n" + chunk_ctx

    def hybrid_search(
        self,
        bm25_results: list[tuple[int, str, str, float]],
        vector_results: list[tuple[int, str, str, float]],
        top_k: int = 5,
        rrf_k: int = 60,
    ) -> list[tuple[int, str, str, float, str]]:
        """Reciprocal Rank Fusion (RRF) untuk merge BM25 + vector results.

        RRF score = Σ 1 / (k + rank_i) untuk setiap result list.

        Returns:
            List of (chunk_id, doc_name, content, rrf_score, retrieval_method)
            sorted descending by rrf_score.
        """
        # Build rank map per result list
        scores: dict[int, float] = {}
        meta: dict[int, tuple[str, str]] = {}   # chunk_id → (doc_name, content)
        methods: dict[int, list[str]] = {}

        def _add_ranked(results: list[tuple[int, str, str, float]], label: str) -> None:
            for rank, (chunk_id, doc_name, content, _score) in enumerate(results, start=1):
                scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (rrf_k + rank)
                meta[chunk_id] = (doc_name, content)
                methods.setdefault(chunk_id, []).append(label)

        _add_ranked(bm25_results, "bm25")
        _add_ranked(vector_results, "vector")

        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        result: list[tuple[int, str, str, float, str]] = []
        for chunk_id, rrf_score in ranked[:top_k]:
            doc_name, content = meta[chunk_id]
            method = "+".join(methods.get(chunk_id, ["bm25"]))
            result.append((chunk_id, doc_name, content, round(rrf_score, 6), method))
        return result

    def is_info_query(self, user_text: str) -> bool:
        lowered = user_text.lower()
        tokens = set(self._tokenize(user_text))
        if "?" in lowered:
            return True
        if any(trigger in tokens for trigger in self._info_triggers):
            return True
        if any(trigger in lowered for trigger in self._info_triggers):
            return True
        return False

    def unknown_info_response(self) -> str:
        return (
            "Maaf, informasi tersebut belum tersedia di sistem saya. "
            "Silakan menghubungi resepsionis atau petugas perusahaan untuk bantuan lebih lanjut."
        )

    def out_of_scope_response(self) -> str:
        return (
            "Maaf, saya hanya dapat membantu informasi yang berkaitan dengan "
            "perusahaan dan kunjungan di area ini."
        )

    def lookup_faq_answer(self, user_text: str, top_k: int = 8) -> str | None:
        query_tokens = set(self._expand_query_tokens(self._tokenize(user_text)))
        if not query_tokens:
            return None

        # Prefer dedicated FAQ records managed from admin panel.
        direct_answer = self._lookup_static_faq_entries(user_text, query_tokens)
        if direct_answer:
            return direct_answer

        # Backward compatible fallback: parse Q/A pattern from uploaded chunks.
        return self._lookup_chunk_qa_answer(user_text, query_tokens, top_k=max(3, int(top_k)))

    def _lookup_static_faq_entries(
        self,
        user_text: str,
        query_tokens: set[str],
    ) -> str | None:
        if not self._faq_entries:
            return None

        query_core_tokens = self._meaningful_faq_tokens(query_tokens)
        query_entities = self._extract_entity_tokens(user_text)
        if not query_core_tokens and not query_entities:
            return None

        best_score = -1.0
        best_answer: str | None = None
        lowered_query = user_text.strip().lower()

        for entry in self._faq_entries:
            question = str(entry.get("question") or "").strip()
            answer = str(entry.get("answer") or "").strip()
            if not question or not answer:
                continue

            question_tokens = set(entry.get("question_tokens") or [])
            keyword_tokens = set(entry.get("keyword_tokens") or [])
            question_core_tokens = set(entry.get("question_core_tokens") or [])
            answer_core_tokens = set(entry.get("answer_core_tokens") or [])
            keyword_core_tokens = set(entry.get("keyword_core_tokens") or [])
            entity_tokens = set(entry.get("entity_tokens") or [])

            entity_overlap = len(query_entities.intersection(entity_tokens))
            if query_entities and entity_overlap == 0:
                continue

            q_overlap = len(query_core_tokens.intersection(question_core_tokens))
            a_overlap = len(query_core_tokens.intersection(answer_core_tokens))
            k_overlap = len(query_core_tokens.intersection(keyword_core_tokens))
            generic_q_overlap = len(query_tokens.intersection(question_tokens.union(keyword_tokens))) - q_overlap

            score = float(
                (entity_overlap * 6.0)
                + (q_overlap * 2.4)
                + (k_overlap * 1.8)
                + (a_overlap * 0.6)
                + (max(0, generic_q_overlap) * 0.1)
            )

            lowered_question = question.lower()
            if lowered_query and lowered_query in lowered_question:
                score += 2.2
            if lowered_query and lowered_question in lowered_query:
                score += 1.5

            if score > best_score:
                best_score = score
                best_answer = answer

        if best_score <= 0.0:
            return None
        return best_answer

    def _lookup_chunk_qa_answer(
        self,
        user_text: str,
        query_tokens: set[str],
        top_k: int,
    ) -> str | None:
        query_core_tokens = self._meaningful_faq_tokens(query_tokens)
        query_entities = self._extract_entity_tokens(user_text)
        if not query_core_tokens and not query_entities:
            return None

        rows = self.search_chunks(user_text, top_k=top_k)
        if not rows:
            return None

        best_score = -1.0
        best_answer: str | None = None

        for _, _doc_name, content, _score in rows:
            qa_pairs = re.findall(
                r"Tanya:\s*(.*?)\s*Jawab:\s*(.*?)(?=\n\s*Tanya:|\Z)",
                str(content or ""),
                flags=re.IGNORECASE | re.DOTALL,
            )
            for raw_q, raw_a in qa_pairs:
                question = re.sub(r"\s+", " ", (raw_q or "").strip())
                answer = re.sub(r"\s+", " ", (raw_a or "").strip())
                if not answer:
                    continue

                question_tokens = set(self._expand_query_tokens(self._tokenize(question)))
                answer_tokens = set(self._expand_query_tokens(self._tokenize(answer)))
                question_entities = self._extract_entity_tokens(question)
                answer_entities = self._extract_entity_tokens(answer)
                entity_overlap = len(query_entities.intersection(question_entities.union(answer_entities)))
                if query_entities and entity_overlap == 0:
                    continue

                q_overlap = len(query_core_tokens.intersection(self._meaningful_faq_tokens(question_tokens)))
                a_overlap = len(query_core_tokens.intersection(self._meaningful_faq_tokens(answer_tokens)))
                generic_q_overlap = len(query_tokens.intersection(question_tokens)) - q_overlap

                score = float(
                    (entity_overlap * 6.0)
                    + (q_overlap * 2.2)
                    + (a_overlap * 0.8)
                    + (max(0, generic_q_overlap) * 0.1)
                )
                if user_text.strip().lower() in question.lower():
                    score += 1.8

                if score > best_score:
                    best_score = score
                    best_answer = answer

        if best_score <= 0.0:
            return None
        return best_answer

    def detect_intent(self, user_text: str) -> tuple[str | None, float]:
        tokens = set(self._tokenize(user_text))
        if not tokens:
            return None, 0.0

        best_intent: str | None = None
        best_hits = 0
        for intent_name, hints in _INTENT_GROUP_TERMS.items():
            hits = len(tokens.intersection(hints))
            if hits > best_hits:
                best_hits = hits
                best_intent = intent_name

        if best_intent is None:
            return None, 0.0

        confidence = min(0.95, 0.55 + (0.15 * best_hits))
        return best_intent, round(confidence, 2)

    def extract_entities(self, user_text: str) -> list[str]:
        tokens = self._tokenize(user_text)
        if not tokens:
            return []
        entities: list[str] = []
        seen: set[str] = set()
        for token in tokens:
            normalized = self._canonicalize_token(token)
            if normalized in _ENTITY_TERMS and normalized not in seen:
                seen.add(normalized)
                entities.append(normalized)
        return entities

    def extract_primary_entity(self, user_text: str) -> str | None:
        entities = self.extract_entities(user_text)
        return entities[0] if entities else None

    def has_entity_hint(self, user_text: str) -> bool:
        return bool(self.extract_entities(user_text))

    def assess_scope(self, user_text: str, min_confidence: float = 0.7) -> QueryScopeAssessment:
        lowered = user_text.lower()
        tokens = set(self._tokenize(user_text))
        intent, confidence = self.detect_intent(user_text)

        domain_hits = tokens.intersection(self._domain_terms)
        has_company_name = self.company_name.lower() in lowered
        has_greeting = bool(tokens.intersection(_GREETING_TERMS))
        has_out_of_scope = bool(tokens.intersection(_OUT_OF_SCOPE_TERMS))

        in_scope = bool(domain_hits) or has_company_name or has_greeting or (intent is not None)
        if has_out_of_scope and not (bool(domain_hits) or has_company_name):
            in_scope = False
        if intent is not None and confidence < min_confidence and not has_company_name and not domain_hits:
            in_scope = False

        return QueryScopeAssessment(
            in_scope=in_scope,
            intent=intent,
            confidence=confidence,
            intent_supported=bool(intent),
        )

    @staticmethod
    def _score_confidence(score: float, threshold: float) -> float:
        """Normalize a raw match score into 0..1 confidence.

        Uses a simple ratio so that confidence ~= 0.5 when score == threshold
        and approaches 1.0 around 2x threshold.
        """
        safe_threshold = max(1e-6, float(threshold))
        confidence = score / (safe_threshold * 2.0)
        return max(0.0, min(1.0, confidence))

    # Document chunk BM25
    def load_faq_entries(self, entries: list[dict]) -> None:
        normalized: list[dict[str, object]] = []
        for item in entries:
            question = re.sub(r"\s+", " ", str(item.get("question") or "").strip())
            answer = re.sub(r"\s+", " ", str(item.get("answer") or "").strip())
            if not question or not answer:
                continue
            keywords_raw = item.get("keywords") or []
            if isinstance(keywords_raw, str):
                keywords_raw = [segment.strip() for segment in keywords_raw.split(",")]
            keywords = [
                str(value).strip()
                for value in keywords_raw
                if str(value).strip()
            ]
            keyword_tokens: set[str] = set()
            for keyword in keywords:
                keyword_tokens.update(self._expand_query_tokens(self._tokenize(keyword)))
            question_tokens = set(self._expand_query_tokens(self._tokenize(question)))
            answer_tokens = set(self._expand_query_tokens(self._tokenize(answer)))
            entity_tokens = self._extract_entity_tokens(question)
            entity_tokens.update(self._extract_entity_tokens(answer))
            for keyword in keywords:
                entity_tokens.update(self._extract_entity_tokens(keyword))
            normalized.append(
                {
                    "faq_id": int(item.get("faq_id") or 0),
                    "question": question,
                    "answer": answer,
                    "keywords": keywords,
                    "question_tokens": question_tokens,
                    "answer_tokens": answer_tokens,
                    "question_core_tokens": self._meaningful_faq_tokens(question_tokens),
                    "answer_core_tokens": self._meaningful_faq_tokens(answer_tokens),
                    "keyword_tokens": keyword_tokens,
                    "keyword_core_tokens": self._meaningful_faq_tokens(keyword_tokens),
                    "entity_tokens": entity_tokens,
                }
            )
        self._faq_entries = normalized

    def load_chunks(self, chunks: list[tuple[int, int, str, str, int]]) -> None:
        self._doc_chunks = chunks
        self._chunk_lookup = {}
        for chunk_id, doc_id, doc_name, content, chunk_index in chunks:
            self._chunk_lookup[(doc_id, chunk_index)] = (doc_name, content)
        self._rebuild_bm25()

    def search_chunks(self, query: str, top_k: int = 3) -> list[tuple[int, str, str, float]]:
        results = self._search_chunks_with_meta(query, top_k=top_k)
        return [(chunk_id, doc_name, content, score) for chunk_id, _, doc_name, content, _, score in results]

    def _search_chunks_with_meta(
        self,
        query: str,
        top_k: int = 3,
    ) -> list[tuple[int, int, str, str, int, float]]:
        if self._bm25_index is None or not self._doc_chunks:
            return []
        raw_tokens = self._tokenize(query)
        query_tokens = self._expand_query_tokens(raw_tokens)
        if not query_tokens:
            return []

        scores = self._bm25_index.get_scores(query_tokens)
        threshold = self.bm25_min_score
        if len(raw_tokens) <= 4:
            threshold = max(0.9, threshold * 0.65)

        indexed: list[tuple[int, float]] = []
        query_set = set(raw_tokens)
        query_phrase = query.strip().lower()
        if len(query_phrase.split()) < 2:
            query_phrase = ""
        for i, base_score in enumerate(scores):
            score = float(base_score)
            content = self._doc_chunks[i][3]
            chunk_tokens = set(self._tokenize(content))
            overlap = len(query_set.intersection(chunk_tokens))
            phrase_boost = 1.1 if query_phrase and query_phrase in content.lower() else 0.0
            combined = score + (0.35 * overlap) + phrase_boost
            if score > threshold or overlap >= 2:
                indexed.append((i, combined))
        indexed.sort(key=lambda x: x[1], reverse=True)

        result: list[tuple[int, int, str, str, int, float]] = []
        for i, score in indexed[:top_k]:
            chunk_id, doc_id, doc_name, content, chunk_index = self._doc_chunks[i]
            result.append((chunk_id, doc_id, doc_name, content, chunk_index, score))
        return result

    def _rebuild_bm25(self) -> None:
        if not self._doc_chunks or not _HAS_BM25:
            self._bm25_index = None
            return
        corpus = [self._tokenize(c[3]) for c in self._doc_chunks]
        self._bm25_index = _BM25Plus(corpus)

    def _chunks_as_context(
        self,
        user_text: str,
        min_confidence: float | None = None,
        vector_results: list[tuple[int, str, str, float]] | None = None,
    ) -> str | None:
        """Build context string from BM25 results, optionally merged with vector results via RRF."""
        bm25_meta = self._search_chunks_with_meta(user_text, top_k=5)

        # Confidence filter (BM25 only path)
        if min_confidence is not None and bm25_meta and not vector_results:
            bm25_meta = [
                item for item in bm25_meta
                if self._score_confidence(float(item[5]), float(self.bm25_min_score)) >= min_confidence
            ]

        # Convert BM25 meta to flat tuple for hybrid_search()
        bm25_flat: list[tuple[int, str, str, float]] = [
            (item[0], item[2], item[3], item[5]) for item in bm25_meta
        ]

        # Merge via RRF when vector results available
        if vector_results:
            hybrid = self.hybrid_search(bm25_flat, vector_results, top_k=5)
            # Build selected list from hybrid results
            selected_lines: list[str] = []
            seen_ids: set[int] = set()
            for chunk_id, doc_name, content, _score, method in hybrid[:5]:
                if chunk_id in seen_ids:
                    continue
                seen_ids.add(chunk_id)
                selected_lines.append(
                    f"[Dokumen: {doc_name} | {method}] {content}"
                )
            return "\n".join(selected_lines) if selected_lines else None

        # BM25-only path (original behaviour)
        if not bm25_meta:
            return None
        window = 1
        max_chunks = 5
        selected: list[tuple[int, int, str, str]] = []
        seen: set[tuple[int, int]] = set()

        for _, doc_id, _, _, chunk_index, _ in bm25_meta:
            for offset in range(-window, window + 1):
                key = (doc_id, chunk_index + offset)
                if key in seen:
                    continue
                hit = self._chunk_lookup.get(key)
                if not hit:
                    continue
                hit_doc_name, hit_content = hit
                selected.append((doc_id, chunk_index + offset, hit_doc_name, hit_content))
                seen.add(key)
                if len(selected) >= max_chunks:
                    break
            if len(selected) >= max_chunks:
                break

        lines = []
        for _, chunk_index, doc_name, content in selected:
            lines.append(f"[Dokumen: {doc_name} | Bagian {chunk_index + 1}] {content}")
        return "\n".join(lines)

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        return re.findall(r"[a-zA-Z0-9]+", text.lower())

    @staticmethod
    def _canonicalize_token(token: str) -> str:
        lowered = str(token or "").strip().lower()
        return _TOKEN_CANONICAL_MAP.get(lowered, lowered)

    @staticmethod
    def _stem_token(token: str) -> str:
        for suffix in _COMMON_SUFFIXES:
            if token.endswith(suffix) and len(token) > len(suffix) + 2:
                return token[: -len(suffix)]
        return token

    def _expand_query_tokens(self, tokens: list[str]) -> list[str]:
        if not tokens:
            return []
        expanded: list[str] = []
        seen: set[str] = set()

        def _append(token: str) -> None:
            if not token or token in seen:
                return
            seen.add(token)
            expanded.append(token)

        for token in tokens:
            normalized = self._canonicalize_token(token)
            _append(normalized)
            stemmed = self._stem_token(normalized)
            _append(stemmed)
            group = _SYNONYM_LOOKUP.get(normalized) or _SYNONYM_LOOKUP.get(token)
            if group:
                for synonym in group:
                    _append(self._canonicalize_token(synonym))
        return expanded

    def _extract_entity_tokens(self, text: str) -> set[str]:
        expanded_tokens = set(self._expand_query_tokens(self._tokenize(text)))
        return {token for token in expanded_tokens if token in _ENTITY_TERMS}

    @staticmethod
    def _meaningful_faq_tokens(tokens: set[str]) -> set[str]:
        return {
            token
            for token in tokens
            if len(token) > 2 and token not in _FAQ_GENERIC_TOKENS
        }
