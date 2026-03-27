from __future__ import annotations

import datetime as _dt
import re
from dataclasses import dataclass
from typing import Callable

from app.models import IntentOutput, IntentType
from app.services.intent import IntentCategory, IntentClassification, IntentClassifierService
from app.services.knowledge import KnowledgeBaseService
from app.services.memory import ConversationMemoryManager


@dataclass
class QueryAnalysis:
    resolved_query: str
    info_query: bool
    in_scope: bool
    intent_name: str | None
    intent_confidence: float
    company_query: bool
    use_knowledge_direct: bool
    use_fallback: bool
    fallback_response: str | None
    ask_clarification: bool
    clarification_response: str | None
    forced_intent: IntentType | None


class QueryRoutingService:
    FOLLOWUP_MARKERS = {
        "disebelah mana",
        "di sebelah mana",
        "sebelah mana",
        "dekat mana",
        "deket mana",
        "di mana itu",
        "dimana itu",
        "yang mana",
        "yang tadi",
        "yang barusan",
        "maksudnya yang mana",
        "yang itu",
        "itu yang mana",
        "arahnya ke mana",
        "arahnya kemana",
        "yang dekat",
        "yang di",
        "yang lantai",
        "yang sebelah",
        "itu dimana",
        "lokasinya",
        "posisinya",
        "arahnya",
        "dekat lift",
        "dekat pintu",
    }
    FOLLOWUP_LOCATION_SINGLETONS = {
        "mana",
        "dimana",
        "di mana",
        "dekat mana",
        "deket mana",
        "sebelah mana",
        "yang mana",
    }
    ELABORATION_FOLLOWUP_MARKERS = {
        "jelaskan",
        "ya jelaskan",
        "iyaa jelaskan",
        "iya jelaskan",
        "oke jelaskan",
        "ok jelaskan",
        "lanjut",
        "lanjutkan",
        "coba jelaskan",
        "bisa dijelaskan",
        "tolong jelaskan",
        "boleh jelaskan",
        "ya",
        "iya",
        "iyaa",
        "oke",
        "ok",
        "sip",
    }
    FOLLOWUP_COMPARATIVE_MARKERS = {
        "dekat mana",
        "deket mana",
        "sebelah mana",
        "yang mana",
        "mana yang",
        "lebih dekat",
        "lebih deket",
        "paling dekat",
        "terdekat",
    }
    LOCATION_HINTS = {
        "lantai",
        "lobi",
        "lobby",
        "dekat",
        "sisi",
        "sebelah",
        "blok",
        "gedung",
        "sayap",
        "area",
    }
    DEFAULT_COMPANY_INTENTS = {
        "facility_location",
        "employee_search",
        "department_location",
        "meeting_room",
        "operational_hours",
        "location",
        "facility",
        "hours",
        "profile",
        "visit",
        "contact",
        "safety",
        "products",
    }

    def __init__(
        self,
        *,
        knowledge: KnowledgeBaseService,
        intent_classifier: IntentClassifierService,
        memory: ConversationMemoryManager,
        knowledge_intent_confidence_threshold: float = 0.6,
        company_intents: set[str] | None = None,
    ) -> None:
        self.knowledge = knowledge
        self.intent_classifier = intent_classifier
        self.memory = memory
        self.knowledge_intent_confidence_threshold = float(knowledge_intent_confidence_threshold)
        self.company_intents = set(company_intents or self.DEFAULT_COMPANY_INTENTS)

    def is_followup_query(self, text: str) -> bool:
        lowered = (text or "").lower().strip()
        if not lowered:
            return False
        if lowered in self.FOLLOWUP_LOCATION_SINGLETONS:
            return True
        if any(marker in lowered for marker in self.FOLLOWUP_MARKERS):
            return True
        tokens = lowered.split()
        if len(tokens) <= 3 and any(tok in self.LOCATION_HINTS for tok in tokens):
            return True
        return False

    def intent_shortcut_output(self, classification: IntentClassification) -> IntentOutput | None:
        if classification.category == IntentCategory.GREETING:
            greeting_from_faq = self.knowledge.lookup_faq_answer(classification.raw_text, top_k=8)
            if greeting_from_faq:
                return IntentOutput(
                    response=self._render_faq_greeting(greeting_from_faq),
                    intent=IntentType.REQUEST_GENERAL_INFO,
                    target_employee=None,
                )
            return IntentOutput(
                response=(
                    f"Selamat {self._time_of_day()}. Selamat datang di {self.knowledge.company_name}. "
                    "Ada yang bisa saya bantu?"
                ),
                intent=IntentType.REQUEST_GENERAL_INFO,
                target_employee=None,
            )
        if classification.category == IntentCategory.END_SESSION:
            return IntentOutput(
                response="Terima kasih. Sesi akan saya akhiri.",
                intent=IntentType.END_SESSION,
                target_employee=None,
            )
        if classification.category == IntentCategory.SMALLTALK:
            return IntentOutput(
                response=(
                    "Saya fokus membantu informasi perusahaan dan kebutuhan kunjungan. "
                    "Jika Anda memerlukan lokasi fasilitas, jam operasional, atau ingin bertemu karyawan, saya bisa bantu."
                ),
                intent=IntentType.REQUEST_GENERAL_INFO,
                target_employee=None,
            )
        if classification.category == IntentCategory.COMPLAINT:
            return IntentOutput(
                response=(
                    "Mohon maaf atas ketidaknyamanannya. Silakan sampaikan kendalanya secara singkat, "
                    "atau hubungi resepsionis agar dapat segera dibantu."
                ),
                intent=IntentType.REQUEST_GENERAL_INFO,
                target_employee=None,
            )
        return None

    def analyze(
        self,
        *,
        session_id: str,
        user_text: str,
        query_text: str,
        force_llm: bool,
        needs_live_search: Callable[[str], bool],
        intent_classification: IntentClassification | None = None,
    ) -> QueryAnalysis:
        classification = intent_classification or self.intent_classifier.classify(user_text)
        classifier_topic = self._classifier_topic(classification)
        classifier_company_query = self._is_classifier_company_query(classification)
        base_query = (query_text or "").strip()
        resolved_query, followup_clarification, is_followup_location = self.resolve_follow_up_location(
            session_id,
            base_query,
        )
        if not is_followup_location:
            resolved_query = self.resolve_query_with_context(session_id, base_query)
        forced_intent = IntentType.FOLLOW_UP_LOCATION if is_followup_location else None
        if followup_clarification:
            return QueryAnalysis(
                resolved_query=resolved_query,
                info_query=True,
                in_scope=True,
                intent_name="follow_up_location",
                intent_confidence=0.9,
                company_query=True,
                use_knowledge_direct=False,
                use_fallback=False,
                fallback_response=None,
                ask_clarification=True,
                clarification_response=followup_clarification,
                forced_intent=IntentType.FOLLOW_UP_LOCATION,
            )

        info_query = self.knowledge.is_info_query(resolved_query) or classification.category in {
            IntentCategory.ASK_INFORMATION,
            IntentCategory.ASK_DIRECTION,
        }
        scope = self.knowledge.assess_scope(
            resolved_query,
            min_confidence=self.knowledge_intent_confidence_threshold,
        )
        intent_name, intent_confidence = self.knowledge.detect_intent(resolved_query)
        if classifier_topic and (
            intent_name is None
            or float(intent_confidence) < float(classification.confidence)
        ):
            intent_name = classifier_topic
            intent_confidence = float(classification.confidence)
        company_query = bool(scope.in_scope or (intent_name in self.company_intents) or classifier_company_query)

        if self._is_ambiguous_query(resolved_query):
            return QueryAnalysis(
                resolved_query=resolved_query,
                info_query=info_query,
                in_scope=scope.in_scope,
                intent_name=intent_name,
                intent_confidence=intent_confidence,
                company_query=company_query,
                use_knowledge_direct=False,
                use_fallback=False,
                fallback_response=None,
                ask_clarification=True,
                clarification_response=(
                    "Boleh diperjelas pertanyaannya? Contohnya: jam operasional, "
                    "lokasi fasilitas, atau prosedur kunjungan."
                ),
                forced_intent=forced_intent,
            )

        if not scope.in_scope and not needs_live_search(user_text) and not force_llm:
            return QueryAnalysis(
                resolved_query=resolved_query,
                info_query=info_query,
                in_scope=False,
                intent_name=intent_name,
                intent_confidence=intent_confidence,
                company_query=False,
                use_knowledge_direct=False,
                use_fallback=True,
                fallback_response=self.knowledge.out_of_scope_response(),
                ask_clarification=False,
                clarification_response=None,
                forced_intent=forced_intent,
            )

        is_company_intent = (
            intent_name in self.company_intents
            and intent_confidence >= self.knowledge_intent_confidence_threshold
        )
        if (
            classifier_topic == "facility_location"
            and classification.confidence >= self.knowledge_intent_confidence_threshold
        ):
            is_company_intent = True

        return QueryAnalysis(
            resolved_query=resolved_query,
            info_query=info_query,
            in_scope=scope.in_scope,
            intent_name=intent_name,
            intent_confidence=intent_confidence,
            company_query=company_query,
            use_knowledge_direct=(is_company_intent and not force_llm),
            use_fallback=False,
            fallback_response=None,
            ask_clarification=False,
            clarification_response=None,
            forced_intent=forced_intent,
        )

    def resolve_follow_up_location(
        self,
        session_id: str,
        query_text: str,
    ) -> tuple[str, str | None, bool]:
        cleaned = (query_text or "").strip()
        if not cleaned:
            return cleaned, None, False
        if not self.is_followup_query(cleaned):
            return cleaned, None, False
        if self.knowledge.has_entity_hint(cleaned):
            rewritten = f"di mana lokasi {cleaned} di dalam gedung"
            return rewritten.strip(), None, True

        context = self.memory.get_context_dict(session_id)
        entities = self._get_context_entities(context)
        if not entities:
            return (
                cleaned,
                "Maksud Anda lokasi apa ya? Misalnya HR, Finance, toilet, atau kantin.",
                True,
            )

        if len(entities) > 1:
            primary_entity = str(context.get("entity") or "").strip().lower()
            lowered = cleaned.lower()
            prefers_primary = (
                primary_entity
                and not self._is_comparative_followup(cleaned)
                and (
                    lowered in self.FOLLOWUP_LOCATION_SINGLETONS
                    or "itu" in lowered
                    or "lokasinya" in lowered
                    or "arahnya" in lowered
                )
            )
            if prefers_primary:
                rewritten = f"di mana lokasi {primary_entity} di dalam gedung"
                location = str(context.get("location") or "").strip()
                if location and not self._has_location_hint(cleaned):
                    rewritten = f"{rewritten} dekat {location}"
                return rewritten.strip(), None, True

            focus_entities = entities[:4]
            entity_phrase = self._join_entities_for_prompt(focus_entities)
            if self._is_comparative_followup(cleaned):
                rewritten = (
                    f"bandingkan lokasi {entity_phrase} di dalam gedung "
                    f"untuk menjawab pertanyaan: {cleaned}"
                )
                return rewritten.strip(), None, True

            return (
                cleaned,
                f"Anda sedang merujuk ke {entity_phrase}. Maksud Anda yang mana?",
                True,
            )

        rewritten = f"di mana lokasi {entities[0]} di dalam gedung"
        location = str(context.get("location") or "").strip()
        if location and not self._has_location_hint(cleaned):
            rewritten = f"{rewritten} dekat {location}"
        return rewritten.strip(), None, True

    def resolve_query_with_context(self, session_id: str, query_text: str) -> str:
        cleaned = (query_text or "").strip()
        if not cleaned:
            return cleaned
        context = self.memory.get_context_dict(session_id)

        lowered = cleaned.lower()
        if self._is_elaboration_followup(lowered):
            last_topic = str(context.get("last_topic") or "").strip().lower()
            entities = self._get_context_entities(context)
            if last_topic == "profile":
                return "jelaskan profil perusahaan secara ringkas"
            if last_topic in {"operational_hours", "hours"}:
                return "jelaskan jam operasional perusahaan"
            if last_topic in {
                "facility_location",
                "location",
                "facility",
                "department_location",
                "meeting_room",
                "follow_up_location",
            } and entities:
                return f"jelaskan lokasi {self._join_entities_for_prompt(entities[:2])} di dalam gedung"
            if entities:
                return f"jelaskan informasi tentang {entities[0]} di perusahaan"

        has_entity = self.knowledge.has_entity_hint(cleaned)
        if not has_entity and self.is_followup_query(cleaned):
            entities = self._get_context_entities(context)
            if entities:
                focus_entities = entities[:4]
                resolved = self._join_entities_for_prompt(focus_entities)
                if len(focus_entities) > 1:
                    resolved = f"konteks {resolved}"
                if context.get("location") and not self._has_location_hint(cleaned):
                    resolved = f"{resolved} di {context['location']}"
                return f"{resolved} {cleaned}".strip()
        return cleaned

    def _is_elaboration_followup(self, text: str) -> bool:
        lowered = (text or "").lower().strip()
        if not lowered:
            return False
        if lowered in self.ELABORATION_FOLLOWUP_MARKERS:
            return True
        if re.fullmatch(r"y+a+", lowered) or re.fullmatch(r"i+y+a+", lowered):
            return True
        if re.match(r"^(?:y+a+|i+y+a+)(?:\s+dong)?\s+jelas(?:kan|in)?\b", lowered):
            return True
        return False

    def _is_comparative_followup(self, text: str) -> bool:
        lowered = (text or "").lower().strip()
        if not lowered:
            return False
        return any(marker in lowered for marker in self.FOLLOWUP_COMPARATIVE_MARKERS)

    @staticmethod
    def _time_of_day() -> str:
        wib = _dt.timezone(_dt.timedelta(hours=7))
        hour = _dt.datetime.now(wib).hour
        if 5 <= hour < 11:
            return "pagi"
        if 11 <= hour < 15:
            return "siang"
        if 15 <= hour < 18:
            return "sore"
        return "malam"

    def _render_faq_greeting(self, text: str) -> str:
        rendered = str(text or "").strip()
        if not rendered:
            return rendered
        rendered = rendered.replace("{time_of_day}", self._time_of_day())
        rendered = rendered.replace("{company_name}", self.knowledge.company_name)
        return rendered

    def _has_location_hint(self, text: str) -> bool:
        lowered = (text or "").lower()
        if re.search(r"lantai\s*\d+", lowered):
            return True
        return any(f" {hint} " in f" {lowered} " for hint in self.LOCATION_HINTS)

    @staticmethod
    def _dedupe_entities(entities: list[str]) -> list[str]:
        unique: list[str] = []
        seen: set[str] = set()
        for entity in entities:
            normalized = entity.strip().lower()
            if not normalized or normalized in seen:
                continue
            seen.add(normalized)
            unique.append(normalized)
        return unique

    def _get_context_entities(self, context: dict[str, object]) -> list[str]:
        raw = context.get("entities")
        if isinstance(raw, list):
            return self._dedupe_entities([str(item) for item in raw])

        legacy_entity = str(context.get("entity") or "").strip().lower()
        return [legacy_entity] if legacy_entity else []

    @staticmethod
    def _join_entities_for_prompt(entities: list[str]) -> str:
        cleaned = [entity.strip() for entity in entities if entity.strip()]
        if not cleaned:
            return ""
        if len(cleaned) == 1:
            return cleaned[0]
        if len(cleaned) == 2:
            return f"{cleaned[0]} dan {cleaned[1]}"
        return f"{', '.join(cleaned[:-1])}, dan {cleaned[-1]}"

    @staticmethod
    def _is_ambiguous_query(text: str) -> bool:
        normalized = re.sub(r"\s+", " ", (text or "").lower()).strip()
        if not normalized:
            return True

        generic_singletons = {
            "apa",
            "gimana",
            "bagaimana",
            "jelaskan",
            "info",
            "informasi",
            "bantu",
            "tolong",
        }
        generic_phrases = {
            "mau tanya",
            "ingin tanya",
            "mohon info",
            "bisa bantu",
            "tanya dong",
        }

        tokens = normalized.split()
        if len(tokens) == 1 and tokens[0] in generic_singletons:
            return True
        if normalized in generic_phrases:
            return True
        return False

    @staticmethod
    def _classifier_topic(classification: IntentClassification) -> str | None:
        category = classification.category
        if category == IntentCategory.ASK_DIRECTION:
            return "facility_location"
        if category in {IntentCategory.CONTACT_EMPLOYEE, IntentCategory.MEET_EMPLOYEE}:
            return "employee_search"
        return None

    @staticmethod
    def _is_classifier_company_query(classification: IntentClassification) -> bool:
        return classification.category in {
            IntentCategory.ASK_INFORMATION,
            IntentCategory.ASK_DIRECTION,
            IntentCategory.CONTACT_EMPLOYEE,
            IntentCategory.MEET_EMPLOYEE,
            IntentCategory.COMPLAINT,
        }
