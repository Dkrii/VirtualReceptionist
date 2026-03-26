"""
app/services/intent.py
──────────────────────
Dedicated Intent Classification Service untuk Virtual Receptionist Kiosk.

Bertanggung jawab mengklasifikasikan intent user sebelum knowledge search.
Pipeline:
    1. Deterministic rules (no GPU, instant)
    2. Keyword-based category groups (no GPU, instant)
    3. Returns IntentClassification dengan confidence + entities
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum


class IntentCategory(str, Enum):
    """Kategori intent yang dikenali oleh kiosk receptionist."""
    GREETING = "greeting"
    END_SESSION = "end_session"
    CONTACT_EMPLOYEE = "contact_employee"
    ASK_INFORMATION = "ask_information"
    ASK_DIRECTION = "ask_direction"
    MEET_EMPLOYEE = "meet_employee"
    SMALLTALK = "smalltalk"
    COMPLAINT = "complaint"
    UNKNOWN = "unknown"


@dataclass
class IntentClassification:
    """Hasil klasifikasi intent dari satu utterance user."""
    category: IntentCategory
    confidence: float                      # 0.0 – 1.0
    entities: list[str] = field(default_factory=list)
    raw_text: str = ""
    method: str = "unknown"               # "deterministic" | "keyword" | "fallback"

    @property
    def primary_entity(self) -> str | None:
        return self.entities[0] if self.entities else None


# ── Keyword groups ────────────────────────────────────────────────────────────

_GREETING_TOKENS: frozenset[str] = frozenset({
    "halo", "hallo", "hai", "hi", "hello",
    "pagi", "siang", "sore", "malam",
    "selamat", "permisi", "assalamualaikum", "waalaikumsalam",
    "om", "swastiastu", "good", "morning", "afternoon", "evening",
})

_END_SESSION_HARD_PATTERNS: tuple[str, ...] = (
    r"\b(end session|akhiri sesi|tolong akhiri|sudah selesai|sesi selesai)\b",
    r"\b(sudahi|bye|goodbye|dadah)\b",
    r"\b(terima kasih|makasih|thank you)\b",
)
_END_SESSION_SINGLETONS: frozenset[str] = frozenset({
    "selesai", "cukup", "udah", "sudah",
})

_CONTACT_KEYWORDS: frozenset[str] = frozenset({
    "hubungi", "panggil", "ketemu", "bertemu",
    "sambungkan", "contact", "call",
    "ingin temui", "mau temui", "mau bertemu", "ingin bertemu",
})

_MEET_EMPLOYEE_KEYWORDS: frozenset[str] = frozenset({
    "janji", "appointment", "temu", "temui", "meeting", "rapat",
    "kunjungan", "visit",
})

_DIRECTION_KEYWORDS: frozenset[str] = frozenset({
    "dimana", "di mana", "lokasi", "ruangan", "lantai",
    "sebelah mana", "bagaimana ke", "arahnya", "lokasinya",
    "toilet", "wc", "mushola", "musala", "kantin", "parkir",
    "lift", "tangga", "lobi", "lobby", "ruang", "gedung",
    "security", "satpam", "resepsionis",
})

_INFORMATION_KEYWORDS: frozenset[str] = frozenset({
    "jam", "buka", "tutup", "operasional", "waktu",
    "alamat", "kontak", "telepon", "nomor", "hubungi",
    "produk", "produksi", "perusahaan", "profil", "sejarah",
    "history", "visi", "misi", "karyawan", "staf", "pegawai",
    "departemen", "divisi", "bagian", "hr", "hrd", "it", "finance",
    "keuangan", "hse", "qc", "qa", "logistik", "purchasing",
    "fasilitas", "wifi", "syarat", "prosedur", "dokumen", "ktp",
    "caranya", "langkah", "cara", "prosedurnya", "bagaimana",
    "brochure", "brosur", "karir", "lowongan", "magang", "rekrutmen",
})

_SMALLTALK_KEYWORDS: frozenset[str] = frozenset({
    "cuaca", "berita", "olahraga", "film", "musik", "lagu",
    "resep", "masak", "lucu", "jokes", "bercanda", "cerita",
    "apa kabar", "bagaimana kabar", "how are you",
})

_COMPLAINT_KEYWORDS: frozenset[str] = frozenset({
    "komplain", "keluhan", "kecewa", "tidak puas",
    "lamban", "lama", "rusak", "bermasalah", "error",
    "tidak bisa", "tidak berfungsi", "mogok",
})

_EMPLOYEE_TITLE_PATTERN = re.compile(
    r"\b(pak|bu|bapak|ibu|mr|mrs|ms)\s+([a-zA-Z]+)\b", re.IGNORECASE
)


class IntentClassifierService:
    """
    Klasifikasi intent sebelum knowledge search.

    Urutan:
        1. Deterministic hard-rules (greeting, end_session)
        2. Keyword-based grouping (direction, information, contact, etc.)
        3. Fallback: UNKNOWN
    """

    # Minimum token length to extract as entity
    _ENTITY_MIN_LEN: int = 3

    def classify(self, text: str) -> IntentClassification:
        """Klasifikasi satu utterance. Selalu mengembalikan hasil, tidak raise."""
        cleaned = (text or "").strip()
        if not cleaned:
            return IntentClassification(
                category=IntentCategory.UNKNOWN,
                confidence=0.0,
                raw_text=cleaned,
                method="deterministic",
            )

        lowered = cleaned.lower()

        # ── 1. Deterministic rules ─────────────────────────────────────────
        det = self._deterministic(cleaned, lowered)
        if det is not None:
            return det

        # ── 2. Keyword scoring ──────────────────────────────────────────────
        tokens = set(re.findall(r"[a-zA-Z0-9]+", lowered))
        entities = self._extract_entities(cleaned)

        scores: dict[IntentCategory, float] = {}

        direction_hits = tokens.intersection(_DIRECTION_KEYWORDS)
        if direction_hits:
            # Penambahan skor jika ada kata tanya lokasi
            has_question = any(w in lowered for w in ("dimana", "di mana", "mana", "lokasi", "arah"))
            scores[IntentCategory.ASK_DIRECTION] = len(direction_hits) * 0.4 + (0.3 if has_question else 0)

        info_hits = tokens.intersection(_INFORMATION_KEYWORDS)
        if info_hits:
            scores[IntentCategory.ASK_INFORMATION] = len(info_hits) * 0.35

        contact_hits = tokens.intersection(_CONTACT_KEYWORDS) or (
            1 if any(kw in lowered for kw in _CONTACT_KEYWORDS) else 0
        )
        if contact_hits:
            scores[IntentCategory.CONTACT_EMPLOYEE] = (
                len(contact_hits) * 0.5 if isinstance(contact_hits, set) else 0.5
            )

        meet_hits = tokens.intersection(_MEET_EMPLOYEE_KEYWORDS)
        # Pertemuan hanya bila ada nama orang
        if meet_hits and entities:
            scores[IntentCategory.MEET_EMPLOYEE] = len(meet_hits) * 0.45

        smalltalk_hits = tokens.intersection(_SMALLTALK_KEYWORDS)
        if smalltalk_hits or any(kw in lowered for kw in _SMALLTALK_KEYWORDS):
            scores[IntentCategory.SMALLTALK] = 0.6

        complaint_hits = tokens.intersection(_COMPLAINT_KEYWORDS)
        if complaint_hits or any(kw in lowered for kw in _COMPLAINT_KEYWORDS):
            scores[IntentCategory.COMPLAINT] = 0.7

        if not scores:
            return IntentClassification(
                category=IntentCategory.UNKNOWN,
                confidence=0.45,
                entities=entities,
                raw_text=cleaned,
                method="fallback",
            )

        best_cat = max(scores, key=lambda k: scores[k])
        raw_conf = scores[best_cat]
        confidence = round(min(0.95, 0.55 + raw_conf * 0.3), 3)

        return IntentClassification(
            category=best_cat,
            confidence=confidence,
            entities=entities,
            raw_text=cleaned,
            method="keyword",
        )

    # ── Internal helpers ───────────────────────────────────────────────────────

    def _deterministic(self, text: str, lowered: str) -> IntentClassification | None:
        """Fast deterministic classification. Returns None if no match."""
        # Greeting
        tokens = set(re.findall(r"[a-zA-Z0-9]+", lowered))
        greeting_hits = tokens.intersection(_GREETING_TOKENS)
        if greeting_hits and len(text) < 70:
            # Pastikan bukan pertanyaan panjang yang kebetulan diawali salam
            word_count = len(text.split())
            if word_count <= 8:
                return IntentClassification(
                    category=IntentCategory.GREETING,
                    confidence=0.95,
                    entities=[],
                    raw_text=text,
                    method="deterministic",
                )

        # End session
        if self._is_end_session(lowered):
            return IntentClassification(
                category=IntentCategory.END_SESSION,
                confidence=0.95,
                entities=[],
                raw_text=text,
                method="deterministic",
            )

        # Contact employee (explicit)
        if self._is_contact_request(lowered):
            entities = self._extract_entities(text)
            return IntentClassification(
                category=IntentCategory.CONTACT_EMPLOYEE,
                confidence=0.9,
                entities=entities,
                raw_text=text,
                method="deterministic",
            )

        return None

    @staticmethod
    def _is_end_session(lowered: str) -> bool:
        """Mirror logic dari llm.py _is_end_session_text untuk konsistensi."""
        for pattern in _END_SESSION_HARD_PATTERNS:
            if re.search(pattern, lowered):
                # Jika ada tanda tanya atau kata tanya, bukan end session
                has_question = any(
                    marker in lowered
                    for marker in ("?", "apa", "bagaimana", "kapan", "dimana", "siapa")
                )
                word_count = len(re.findall(r"[a-zA-Z0-9]+", lowered))
                if word_count <= 6 and not has_question:
                    return True

        stripped = lowered.strip(".!? ")
        return stripped in _END_SESSION_SINGLETONS

    @staticmethod
    def _is_contact_request(lowered: str) -> bool:
        return any(word in lowered for word in _CONTACT_KEYWORDS)

    @classmethod
    def _extract_entities(cls, text: str) -> list[str]:
        """Extract nama orang dan entity kata kunci dari teks."""
        entities: list[str] = []

        # Nama orang dengan title (Pak Budi, Bu Sari, dll)
        for match in _EMPLOYEE_TITLE_PATTERN.finditer(text):
            title = match.group(1).capitalize()
            name = match.group(2).capitalize()
            full = f"{title} {name}"
            if full not in entities:
                entities.append(full)

        # Kata kunci domain dari direction/information groups
        lowered = text.lower()
        domain_words = _DIRECTION_KEYWORDS.union({
            "toilet", "mushola", "musala", "kantin", "parkir", "lift",
            "hr", "hrd", "it", "finance", "hse", "qc", "qa",
            "produksi", "logistik", "purchasing", "marketing", "engineering",
            "resepsionis", "security", "lobi", "lobby",
        })
        toks = re.findall(r"[a-zA-Z0-9]+", lowered)
        for tok in toks:
            if tok in domain_words and len(tok) >= cls._ENTITY_MIN_LEN and tok not in entities:
                entities.append(tok)

        return entities
