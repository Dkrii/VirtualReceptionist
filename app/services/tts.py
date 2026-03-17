from __future__ import annotations

class TTSService:
    def __init__(self, **kwargs) -> None:
        pass

    async def warmup(self) -> None:
        pass

    async def health_check(self) -> tuple[bool, str]:
        return True, 'tts primary=browser (client-side speech synthesis)'

    async def generate_speech(self, text: str, language: str = 'id', speaker_voice: str | None = None) -> str | None:
        return None

    async def speak(self, session_id: str, text: str) -> str | None:
        return None
