from __future__ import annotations

import json
import re
from collections import OrderedDict
from typing import Any

import httpx

from app.models import IntentOutput, IntentType

# Simple thread-safe LRU cache for LLM responses
class _LRUCache:
    def __init__(self, maxsize: int = 64) -> None:
        self._cache: OrderedDict[str, IntentOutput] = OrderedDict()
        self._maxsize = maxsize

    def get(self, key: str) -> IntentOutput | None:
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]
        return None

    def set(self, key: str, value: IntentOutput) -> None:
        if key in self._cache:
            self._cache.move_to_end(key)
        else:
            if len(self._cache) >= self._maxsize:
                self._cache.popitem(last=False)
            self._cache[key] = value

    # Common Indonesian filler/stop words that don't carry semantic weight for caching
    _STOP_WORDS: frozenset[str] = frozenset({
        "apa", "itu", "adalah", "yang", "di", "ke", "dan", "atau",
        "ini", "ada", "ya", "dong", "sih", "kah", "lah", "nih", "deh",
        "bisa", "tolong", "boleh", "mohon", "apakah", "bagaimana", "sebutkan",
    })

    @staticmethod
    def normalize(text: str) -> str:
        """Normalize user text for cache key.

        Steps:
        1. Lowercase + strip punctuation + collapse whitespace.
        2. Remove Indonesian filler/stop words so paraphrases like
           "apa jam operasional?" and "jam operasional" share the same key.
        Returns the stop-word-free form when at least one content word remains;
        otherwise falls back to the raw normalised string.
        """
        raw = re.sub(r"\s+", " ", re.sub(r"[^\w\s]", "", text.lower())).strip()
        tokens = [w for w in raw.split() if w not in _LRUCache._STOP_WORDS]
        return " ".join(tokens) if tokens else raw


class OllamaLLMService:
    # Reuse a single async HTTP client for the lifetime of the service
    _http_client: httpx.AsyncClient | None = None

    def __init__(
        self,
        base_url: str,
        model: str,
        timeout_seconds: float = 20.0,
        max_tokens: int = 120,
        temperature: float = 0.2,
        num_ctx: int = 2048,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout_seconds = timeout_seconds
        self.max_tokens = max(1, int(max_tokens))
        self.temperature = float(temperature)
        self.num_ctx = max(256, int(num_ctx))
        self.available = False
        self._cache = _LRUCache(maxsize=64)
        self._is_warm: bool = False  # True after first successful /api/chat call

    def _client(self) -> httpx.AsyncClient:
        if OllamaLLMService._http_client is None or OllamaLLMService._http_client.is_closed:
            OllamaLLMService._http_client = httpx.AsyncClient(
                timeout=self.timeout_seconds,
                limits=httpx.Limits(max_keepalive_connections=4, max_connections=8),
            )
        return OllamaLLMService._http_client

    async def warmup(self) -> None:
        """Pre-load the model into RAM/VRAM via the same /api/chat path used for real requests."""
        try:
            # Use /api/chat (same endpoint as generate()) so Ollama loads the model
            # in the exact same context as a real user request.
            resp = await self._client().post(
                f"{self.base_url}/api/chat",
                json={
                    "model": self.model,
                    "stream": False,
                    "keep_alive": "60m",
                    "messages": [{"role": "user", "content": "hai"}],
                    "options": {"num_predict": 1, "num_ctx": 256},
                },
                timeout=120.0,  # model cold-load can take up to ~2 min on first boot
            )
            resp.raise_for_status()
            self._is_warm = True
        except Exception:
            pass  # warmup is best-effort; generate() will use extended timeout as fallback

    def clear_cache(self) -> None:
        """Discard all cached LLM responses. Call after any knowledge base mutation."""
        self._cache = _LRUCache(maxsize=64)

    async def health_check(self) -> tuple[bool, str]:
        try:
            client = self._client()
            response = await client.get(f"{self.base_url}/api/tags", timeout=5.0)
            response.raise_for_status()
            self.available = True
            return True, f"ollama model endpoint ready ({self.model})"
        except Exception as exc:
            self.available = False
            return False, f"ollama unavailable: {exc}"

    async def generate_intent(
        self,
        user_text: str,
        history: list[dict[str, str]],
        knowledge_context: str | None = None,
        grounded_answer: str | None = None,
        info_query: bool = False,
        live_search_context: str | None = None,
        force_llm: bool = False,
        company_query: bool = False,
    ) -> IntentOutput:
        # â”€â”€ Tier 0: deterministic rules (instant, no GPU) â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
        deterministic = self._deterministic_intent(user_text)
        if deterministic is not None:
            return deterministic

        # â”€â”€ Tier 1: greeting shortcut (instant, no GPU) â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
        greeting = self._greeting_response(user_text)
        if greeting is not None:
            return greeting

        # â”€â”€ Tier 2: knowledge base direct answer (instant, no GPU) â”€â”€â”€â”€â”€â”€â”€â”€â”€
        if grounded_answer and not force_llm:
            return IntentOutput(
                response=grounded_answer,
                intent=IntentType.REQUEST_GENERAL_INFO,
                target_employee=None,
            )

        # Company info asked but not in knowledge context -> redirect, skip Ollama
        if company_query and info_query and not knowledge_context:
            return IntentOutput(
                response=(
                    "Maaf, informasi spesifik tersebut belum tersedia di basis pengetahuan saya. "
                    "Silakan tanyakan langsung ke resepsionis atau staf terkait."
                ),
                intent=IntentType.REQUEST_GENERAL_INFO,
                target_employee=None,
            )

        if not self.available:
            return self._heuristic_response(user_text)

        # â”€â”€ Tier 3: LRU cache check (no GPU) â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
        cache_key = _LRUCache.normalize(user_text)
        cached = self._cache.get(cache_key)
        if cached is not None:
            return cached

        system_prompt = (
            "You are a helpful virtual receptionist. "
            "Answer company related questions using the provided knowledge. "
            "If the question is general, answer in 1-2 short and friendly sentences. "
            "Use previous conversation context when needed. "
            "Reply in the user's language. "
            "Return valid JSON only (no markdown): "
            "{\"response\":\"...\",\"intent\":\"request_contact_employee|request_general_info|follow_up_location|end_session\",\"target_employee\":\"...\"|null}"
        )
        messages: list[dict[str, Any]] = [{"role": "system", "content": system_prompt}]
        if knowledge_context:
            messages.append(
                {
                    "role": "system",
                    "content": "KONTEKS RESMI PERUSAHAAN:\n" + knowledge_context,
                }
            )
        if grounded_answer:
            messages.append(
                {
                    "role": "system",
                    "content": "JAWABAN RESMI PERUSAHAAN (gunakan ini apa adanya jika relevan):\n" + grounded_answer,
                }
            )
        if live_search_context:
            messages.append(
                {
                    "role": "system",
                    "content": "HASIL PENCARIAN WEB (gunakan sebagai referensi untuk pertanyaan terkini):\n" + live_search_context,
                }
            )
        messages.extend(history)
        messages.append({"role": "user", "content": user_text})

        payload = {
            "model": self.model,
            "stream": False,
            "format": "json",
            "keep_alive": "60m",   # keep model loaded in VRAM; unload after 60 min idle
            "options": {
                "num_predict": self.max_tokens,
                "temperature": self.temperature,
                "top_p": 0.85,
                "repeat_penalty": 1.08,
                "num_ctx": self.num_ctx,
                "num_thread": 4,    # cap CPU threads so GPU stays primary
            },
            "messages": messages,
        }

        # Warm mode still needs a sensible floor because some hosts run Ollama on CPU.
        # Cold mode gets extra timeout for model load into RAM/VRAM.
        warm_timeout = max(self.timeout_seconds, 35.0)
        cold_timeout = max(self.timeout_seconds, 90.0)
        effective_timeout = warm_timeout if self._is_warm else cold_timeout

        try:
            response = await self._client().post(
                f"{self.base_url}/api/chat",
                json=payload,
                timeout=effective_timeout,  # extended on cold start, normal after first warm response
            )
            response.raise_for_status()
            data = response.json()
            self._is_warm = True  # model is now loaded; future requests use normal timeout
        except httpx.TimeoutException:
            # One retry in cold mode: the model might have been unloaded after idle.
            # This avoids false "model lambat" on the first question after a long pause.
            if self._is_warm:
                self._is_warm = False
                try:
                    response = await self._client().post(
                        f"{self.base_url}/api/chat",
                        json=payload,
                        timeout=cold_timeout,
                    )
                    response.raise_for_status()
                    data = response.json()
                    self._is_warm = True
                except httpx.TimeoutException:
                    return self._heuristic_response(user_text, timeout_fallback=True)
                except Exception:
                    return self._heuristic_response(user_text, timeout_fallback=False)
            else:
                return self._heuristic_response(user_text, timeout_fallback=True)
        except Exception:
            return self._heuristic_response(user_text, timeout_fallback=False)

        content = data.get("message", {}).get("content", "") or ""

        # Strip markdown code fences (e.g. ```json ... ```) that some models add
        cleaned = re.sub(r"^```(?:json)?\s*", "", content.strip(), flags=re.MULTILINE)
        cleaned = re.sub(r"```\s*$", "", cleaned.strip(), flags=re.MULTILINE).strip()

        parsed: dict[str, Any] | None = None
        # Try full JSON first
        try:
            parsed = json.loads(cleaned)
        except json.JSONDecodeError:
            # Try to extract the first {...} block from the text
            match = re.search(r"\{[^{}]*\}", cleaned, re.DOTALL)
            if match:
                try:
                    parsed = json.loads(match.group())
                except json.JSONDecodeError:
                    pass
            # Try lightweight repair for truncated JSON payloads
            if parsed is None:
                repaired = self._repair_truncated_json(cleaned)
                if repaired is not None:
                    parsed = repaired

        if parsed is not None:
            output = self._normalize(parsed)
        else:
            if grounded_answer:
                output = IntentOutput(
                    response=grounded_answer,
                    intent=IntentType.REQUEST_GENERAL_INFO,
                    target_employee=None,
                )
            else:
                # Model returned plain text â€” use it directly as the response
                response_text = self._safe_plain_response(cleaned)
                if (not response_text) or re.fullmatch(r"[\.\-\u2013\u2014_~\s]+", response_text):
                    response_text = "Baik, ada yang bisa saya bantu?"
                output = IntentOutput(
                    response=response_text,
                    intent=IntentType.REQUEST_GENERAL_INFO,
                    target_employee=None,
                )

        deterministic_after = self._deterministic_intent(user_text)
        if deterministic_after is not None:
            return deterministic_after

        # Store in cache (only for general info â€” donâ€™t cache contact/end-session intents)
        if output.intent == IntentType.REQUEST_GENERAL_INFO:
            self._cache.set(cache_key, output)
        return output

    @staticmethod
    def _repair_truncated_json(text: str) -> dict[str, Any] | None:
        candidate = text.strip()
        if not candidate or candidate[0] not in "[{":
            return None

        out: list[str] = []
        stack: list[str] = []
        in_string = False
        escaped = False

        for ch in candidate:
            out.append(ch)
            if in_string:
                if escaped:
                    escaped = False
                    continue
                if ch == "\\":
                    escaped = True
                    continue
                if ch == '"':
                    in_string = False
                continue

            if ch == '"':
                in_string = True
                continue
            if ch == "{" or ch == "[":
                stack.append(ch)
                continue
            if ch == "}" and stack and stack[-1] == "{":
                stack.pop()
                continue
            if ch == "]" and stack and stack[-1] == "[":
                stack.pop()
                continue

        if in_string:
            out.append('"')

        for opener in reversed(stack):
            out.append("}" if opener == "{" else "]")

        repaired_text = "".join(out)
        try:
            parsed = json.loads(repaired_text)
        except json.JSONDecodeError:
            return None
        return parsed if isinstance(parsed, dict) else None

    @staticmethod
    def _safe_plain_response(text: str) -> str:
        trimmed = text.strip()
        if not trimmed:
            return ""

        jsonish = bool(re.match(r"^[\[{]", trimmed)) and (":" in trimmed or '"' in trimmed)
        if not jsonish:
            return trimmed[:600].strip()

        quoted = [q.strip() for q in re.findall(r'"([^"\n]{4,180})"', trimmed)]
        sentence_like = [
            q for q in quoted
            if len(q.split()) >= 4
            and not re.fullmatch(r"[A-Za-z0-9_\-]+", q)
            and ":" not in q
        ]
        if sentence_like:
            unique_lines: list[str] = []
            seen: set[str] = set()
            for item in sentence_like:
                key = item.lower()
                if key in seen:
                    continue
                seen.add(key)
                unique_lines.append(item)
                if len(unique_lines) >= 3:
                    break
            if unique_lines:
                return "\n".join(f"- {line}" for line in unique_lines)

        return "Informasi ditemukan, tetapi format jawaban tidak rapi. Silakan minta saya menjelaskan ulang secara singkat."

    def _normalize(self, data: dict[str, Any]) -> IntentOutput:
        raw_intent = str(data.get("intent", "")).strip().lower()
        if raw_intent == IntentType.REQUEST_CONTACT_EMPLOYEE.value:
            intent = IntentType.REQUEST_CONTACT_EMPLOYEE
        elif raw_intent == IntentType.FOLLOW_UP_LOCATION.value:
            intent = IntentType.FOLLOW_UP_LOCATION
        elif raw_intent == IntentType.END_SESSION.value:
            intent = IntentType.END_SESSION
        else:
            intent = IntentType.REQUEST_GENERAL_INFO

        response = str(data.get("response") or "").strip()
        if (not response) or re.fullmatch(r"[\.\-\u2013\u2014_~\s]+", response):
            response = "Baik, saya bantu."

        target_employee_raw = data.get("target_employee")
        target_employee: str | None = None
        if target_employee_raw is not None:
            normalized_employee = str(target_employee_raw).strip()
            if normalized_employee and normalized_employee.lower() not in {"null", "none", "-", "n/a", "na"}:
                target_employee = normalized_employee

        return IntentOutput(
            response=response,
            intent=intent,
            target_employee=target_employee,
        )

    def _heuristic_response(self, text: str, timeout_fallback: bool = False) -> IntentOutput:
        deterministic = self._deterministic_intent(text)
        if deterministic is not None:
            return deterministic

        fallback_text = (
            "Maaf, model AI sedang lambat. "
            if timeout_fallback
            else ""
        ) + "Saya siap bantu informasi umum terkait perusahaan."
        return IntentOutput(
            response=fallback_text,
            intent=IntentType.REQUEST_GENERAL_INFO,
            target_employee=None,
        )

    @staticmethod
    def _greeting_response(text: str) -> IntentOutput | None:
        """Return instant greeting reply without hitting Ollama."""
        lowered = text.lower().strip()
        greetings = (
            "halo", "hallo", "hai", "hi ", "hi,", "he", "hey", "hello",
            "selamat pagi", "selamat siang", "selamat sore", "selamat malam",
            "selamat datang", "good morning", "good afternoon", "good evening",
            "pagi", "siang", "sore", "malam",
            "permisi", "assalamualaikum", "om swastiastu",
        )
        # Only match if the entire text is (nearly) a greeting
        is_greeting = any(lowered.startswith(g) for g in greetings) and len(lowered) < 60
        if not is_greeting:
            return None

        # Time-aware greeting
        from datetime import datetime, timezone, timedelta
        hour = datetime.now(timezone(timedelta(hours=7))).hour  # WIB
        if hour < 11:
            waktu = "Selamat pagi"
        elif hour < 15:
            waktu = "Selamat siang"
        elif hour < 18:
            waktu = "Selamat sore"
        else:
            waktu = "Selamat malam"

        reply = (
            f"{waktu}! Selamat datang di PT Akebono Brake Astra Indonesia. "
            "Ada yang bisa saya bantu?"
        )
        return IntentOutput(
            response=reply,
            intent=IntentType.REQUEST_GENERAL_INFO,
            target_employee=None,
        )

    @staticmethod
    def _extract_employee_name(text: str) -> str | None:
        match = re.search(r"(pak|bu|bapak|ibu)\s+([a-zA-Z]+)", text, re.IGNORECASE)
        if match:
            title = match.group(1).capitalize()
            name = match.group(2).capitalize()
            return f"{title} {name}"
        return None

    def _deterministic_intent(self, text: str) -> IntentOutput | None:
        lowered = text.lower().strip()
        if not lowered:
            return None

        if self._is_end_session_text(lowered):
            return IntentOutput(
                response="Terima kasih. Sesi akan saya akhiri.",
                intent=IntentType.END_SESSION,
                target_employee=None,
            )

        if self._is_contact_request(lowered):
            employee = self._extract_employee_name(text)
            return IntentOutput(
                response="Baik, saya akan membantu menghubungi pegawai yang dimaksud.",
                intent=IntentType.REQUEST_CONTACT_EMPLOYEE,
                target_employee=employee,
            )
        return None

    @staticmethod
    def _is_contact_request(lowered_text: str) -> bool:
        contact_keywords = (
            "hubungi",
            "panggil",
            "ketemu",
            "bertemu",
            "sambungkan",
            "contact",
            "call",
        )
        return any(word in lowered_text for word in contact_keywords)

    @staticmethod
    def _is_end_session_text(lowered_text: str) -> bool:
        # [F5] Strict patterns only â€” avoid false positives on words like "selesai" in questions
        hard_end_patterns = (
            r"\b(end session|akhiri sesi|tolong akhiri|sudah selesai|sesi selesai)\b",
            # standalone goodbye words â€” NOT bare "selesai"/"cukup" which appear in normal sentences
            r"\b(sudahi|bye|goodbye|dadah)\b",
        )
        for pattern in hard_end_patterns:
            if re.search(pattern, lowered_text):
                return True

        # "selesai" / "cukup" only trigger end-session if the entire utterance is short and
        # contains just those words (not "sudah selesai prosesnya?", "cukup jauh", etc.)
        stripped = lowered_text.strip(".!? ")
        if stripped in {"selesai", "cukup", "udah", "sudah"}:
            return True

        has_thanks = any(
            phrase in lowered_text for phrase in ("terima kasih", "makasih", "thank you")
        )
        if not has_thanks:
            return False

        word_count = len(re.findall(r"[a-zA-Z0-9]+", lowered_text))
        has_follow_up = any(
            marker in lowered_text
            for marker in ("?", "apa", "bagaimana", "kapan", "dimana", "siapa", "how", "what", "where")
        )
        return word_count <= 5 and not has_follow_up

    @staticmethod
    def _is_summarize_request(text: str) -> bool:
        """Return True if the user wants a shorter/summary version of the last reply."""
        lowered = text.lower().strip()
        # Direct summarize keywords
        summarize_patterns = (
            r"\b(ringkas|ringkaskan|diringkas|ringkasnya)\b",
            r"\b(singkat|singkatkan|disingkat|singkatnya|lebih singkat)\b",
            r"\b(pendek|pendekin|diperpendek|lebih pendek)\b",
            r"\b(persingkat|persingkatan)\b",
            r"\b(summary|summarize|summarise|shorten)\b",
            r"\b(intinya|poinnya|poin penting|inti saja|inti nya)\b",
            r"\b(kesimpulan|kesimpulannya)\b",
            r"(terlalu panjang|kebanyakan|kelamaan|terlalu banyak)",
        )
        return any(re.search(p, lowered) for p in summarize_patterns)

    @staticmethod
    def _deterministic_summarize(text: str) -> str:
        """Shorten a long answer to 1-3 key sentences or bullet points.

        Strategy:
        - If text contains numbered steps (1., 2., â€¦) keep only the first 3 steps.
        - If text uses dash/bullet lines, keep the first 3 bullets.
        - Otherwise split on sentence boundaries and keep the first 2 meaningful sentences.
        All results are prefixed with "Singkatnya, " when truncation occurred.
        """
        stripped = text.strip()

        # â”€â”€ Numbered list (1. â€¦ 2. â€¦ 3. â€¦) â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
        numbered = re.findall(r"(?:^|\n)\s*\d+\.\s+.+", stripped)
        if len(numbered) >= 3:
            kept = [n.strip() for n in numbered[:3]]
            prefix = re.split(r"\n?\s*1\.", stripped)[0].strip()
            head = (prefix + " " if prefix else "") + "1." + kept[0].split("1.", 1)[-1] if "1." in kept[0] else " ".join(kept)
            intro = (prefix.rstrip(":") + ": ") if prefix else ""
            body = "; ".join(n.lstrip("0123456789. ") for n in kept)
            total = len(numbered)
            suffix = f" (dan {total - 3} poin lainnya)" if total > 3 else ""
            return f"Singkatnya, {intro}{body}{suffix}."

        # â”€â”€ Bullet list (- / â€¢) â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
        bullets = re.findall(r"(?:^|\n)\s*[-â€¢]\s+.+", stripped)
        if len(bullets) >= 3:
            intro_match = re.split(r"\n?\s*[-â€¢]", stripped)
            intro = intro_match[0].strip().rstrip(":") if intro_match else ""
            body = "; ".join(b.strip().lstrip("-â€¢ ").strip() for b in bullets[:3])
            total = len(bullets)
            suffix = f" (dan {total - 3} lainnya)" if total > 3 else ""
            lead = (intro + ": ") if intro else ""
            return f"Singkatnya, {lead}{body}{suffix}."

        # â”€â”€ Prose: keep first 2 meaningful sentences â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", stripped) if len(s.strip()) > 15]
        if not sentences:
            return stripped[:200] + ("â€¦" if len(stripped) > 200 else "")
        if len(sentences) <= 2:
            return stripped  # already short enough
        summary = " ".join(sentences[:2])
        return f"Singkatnya, {summary}"
