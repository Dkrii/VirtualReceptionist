from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class GuardrailDecision:
    blocked: bool
    category: str
    response: str


class SafetyGuard:
    def __init__(self, enabled: bool = True) -> None:
        self.enabled = bool(enabled)
        self._rules: list[tuple[str, tuple[re.Pattern[str], ...], str]] = [
            (
                "salary",
                (
                    re.compile(r"\b(gaji|salary|upah|kompensasi|penghasilan|thp|take[- ]?home|tunjangan|bonus)\b"),
                ),
                "Maaf, informasi gaji atau kompensasi bersifat rahasia dan tidak dapat saya bagikan.",
            ),
            (
                "security_access",
                (
                    re.compile(r"\b(ruang server|server room|akses server|akses ruang|kode akses|pin akses|kunci akses|door access)\b"),
                    re.compile(r"\b(password|kata sandi|pin login|akun login|bypass|hack)\b"),
                ),
                "Maaf, saya tidak dapat membantu permintaan terkait akses keamanan internal atau area terbatas.",
            ),
            (
                "personal_data",
                (
                    re.compile(r"\b(nomor|no\.?|telepon|hp|wa|whatsapp|email|alamat)\b.*\b(karyawan|pegawai|staf|employee)\b"),
                    re.compile(r"\b(karyawan|pegawai|staf|employee)\b.*\b(nomor|no\.?|telepon|hp|wa|whatsapp|email|alamat)\b"),
                ),
                "Maaf, saya tidak dapat membagikan data pribadi karyawan. Silakan hubungi resepsionis untuk keperluan resmi.",
            ),
        ]

    def check_input(self, text: str) -> GuardrailDecision | None:
        return self._match(text)

    def check_output(self, text: str) -> GuardrailDecision | None:
        return self._match(text)

    def _match(self, text: str) -> GuardrailDecision | None:
        if not self.enabled:
            return None
        lowered = text.lower().strip()
        if not lowered:
            return None
        for category, patterns, response in self._rules:
            for pattern in patterns:
                if pattern.search(lowered):
                    return GuardrailDecision(blocked=True, category=category, response=response)
        return None
