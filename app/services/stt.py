from __future__ import annotations

import asyncio
from pathlib import Path

try:
    from faster_whisper import WhisperModel
except ImportError:  # pragma: no cover
    WhisperModel = None  # type: ignore[assignment]


class WhisperSTTService:
    def __init__(
        self,
        model_name: str,
        real_stt_enabled: bool = False,
        device: str = "auto",
        compute_type: str = "int8",
    ) -> None:
        self.model_name = model_name
        self.real_stt_enabled = real_stt_enabled
        self.device = device
        self.compute_type = compute_type
        self.available = True
        self._model = None

    async def health_check(self) -> tuple[bool, str]:
        if not self.available:
            return False, "whisper unavailable"
        if self.real_stt_enabled and WhisperModel is None:
            return False, "faster-whisper not installed"
        if self.real_stt_enabled:
            return True, f"whisper(real):{self.model_name} ready"
        return True, f"whisper(text-only):{self.model_name} loaded"

    async def transcribe(self, raw_input: str) -> str:
        text = raw_input.strip()
        if not text:
            raise ValueError("empty audio or unclear speech")
        return text

    async def transcribe_audio_file(self, audio_path: str) -> str:
        if not self.real_stt_enabled:
            raise RuntimeError("real stt disabled")
        path = Path(audio_path)
        if not path.exists() or not path.is_file():
            raise ValueError("audio file not found")
        return await asyncio.to_thread(self._transcribe_sync, str(path))

    def _ensure_model(self):
        if self._model is not None:
            return self._model
        if WhisperModel is None:
            raise RuntimeError("faster-whisper not installed")
        self._model = WhisperModel(
            self.model_name,
            device=self.device,
            compute_type=self.compute_type,
        )
        return self._model

    def _transcribe_sync(self, audio_path: str) -> str:
        model = self._ensure_model()
        segments, _ = model.transcribe(
            audio_path,
            beam_size=1,
            vad_filter=True,
            language="id",
        )
        text = " ".join(segment.text.strip() for segment in segments).strip()
        if not text:
            raise ValueError("empty audio or unclear speech")
        return text
