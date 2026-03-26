from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_name: str = "Virtual Receptionist API"
    debug: bool = False

    # Admin API key — set VR_ADMIN_API_KEY in .env to require auth on /admin/* and /system/reset.
    # Leave empty (default) to disable auth (useful for local dev only).
    admin_api_key: str = ""

    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.2:3b"
    ollama_timeout_seconds: float = 45.0
    llm_answer_mode: str = "auto"
    conversation_llm_hard_timeout_seconds: float = 12.0
    conversation_history_limit: int = 5
    conversation_context_memory_turns: int = 5

    # whisper_model: str = "small"
    whisper_model: str = "tiny"
    stt_real_enabled: bool = False
    stt_device: str = "auto"
    stt_compute_type: str = "int8"

    session_timeout_seconds: int = 60
    proximity_threshold_m: float = 1.0
    proximity_box_ratio_threshold: float = 0.08
    face_match_threshold: float = 0.62
    face_uncertain_threshold: float = 0.52
    face_scan_frames: int = 5
    face_greeting_cooldown_seconds: int = 10
    face_registry_dir: str = "data/face_registry"
    face_presence_poll_ms: int = 300
    face_missing_streak_threshold: int = 2
    face_backend: str = "auto"
    face_lbph_distance_max: float = 120.0
    face_min_profile_samples: int = 1
    face_quality_min_box_ratio: float = 0.015
    face_quality_min_brightness: float = 35.0
    face_quality_max_brightness: float = 220.0
    face_quality_blur_threshold: float = 30.0
    face_recognition_enabled: bool = True
    greeting_guest_template: str = "Selamat datang di PT AKEBONO BRAKE ASTRA INDONESIA. Ada yang bisa saya bantu?"
    greeting_recognized_template: str = "Selamat {time_of_day} {name}. Ada yang bisa saya bantu hari ini?"
    system_language: str = "id-ID"
    company_name: str = "PT AKEBONO BRAKE ASTRA INDONESIA"
    knowledge_enabled: bool = True
    knowledge_bm25_min_score: float = 1.2
    knowledge_intent_confidence_threshold: float = 0.6
    knowledge_context_confidence_threshold: float = 0.45
    knowledge_retrieval_mode: str = "hybrid"
    knowledge_vector_top_k: int = 3
    knowledge_context_max_chunks: int = 3
    knowledge_vector_min_similarity: float = 0.35

    fastpath_enabled: bool = True
    fastpath_router_min_confidence: float = 0.68
    fastpath_l1_ttl_seconds: int = 1800
    fastpath_l1_max_items: int = 512
    fastpath_l2_enabled: bool = True
    fastpath_l2_ttl_seconds: int = 3600
    fastpath_l2_max_items: int = 256
    fastpath_l2_min_similarity: float = 0.92
    fastpath_retrieval_cache_ttl_seconds: int = 900
    fastpath_retrieval_cache_max_items: int = 512

    llm_max_tokens: int = 120
    llm_temperature: float = 0.2
    llm_num_ctx: int = 2048

    embedding_enabled: bool = True
    embedding_model: str = "nomic-embed-text"
    embedding_timeout_seconds: float = 20.0
    guardrail_enabled: bool = True
    live_search_enabled: bool = False
    live_search_max_results: int = 5
    live_search_timeout_seconds: float = 5.0   # keep low; avoids +12s worst-case latency

    whatsapp_service_url: str = "http://localhost:9000"
    whatsapp_required: bool = False
    whatsapp_deferred_enabled: bool = True
    whatsapp_retry_enabled: bool = True
    whatsapp_retry_max_attempts: int = 4
    whatsapp_retry_backoff_seconds: int = 30
    whatsapp_retry_poll_seconds: float = 5.0

    camera_required: bool = False
    microphone_required: bool = True
    database_required: bool = True
    database_backend: str = "postgresql"
    database_host: str = "localhost"
    database_port: int = 5432
    database_name: str = "virtual_receptionist"
    database_user: str = "postgres"
    database_password: str = "postgres"
    database_sslmode: str = "disable"
    database_url: str | None = None
    database_connect_timeout_seconds: float = 5.0
    database_pool_min_size: int = 2
    database_pool_max_size: int = 10
    database_auto_init_schema: bool = True

    # Redis cache — disabled by default; enable by setting VR_REDIS_ENABLED=true
    redis_enabled: bool = False
    redis_url: str = "redis://localhost:6379/0"
    redis_default_ttl_seconds: int = 300
    redis_max_in_process: int = 512

    model_config = SettingsConfigDict(
        env_prefix="VR_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    def get_database_url(self) -> str:
        if self.database_url:
            return self.database_url
        return (
            f"{self.database_backend}://{self.database_user}:{self.database_password}"
            f"@{self.database_host}:{self.database_port}/{self.database_name}"
            f"?sslmode={self.database_sslmode}"
        )

    def get_safe_database_url(self) -> str:
        url = self.get_database_url()
        if "://" not in url or "@" not in url:
            return url
        scheme, remainder = url.split("://", 1)
        credentials, host_part = remainder.split("@", 1)
        if ":" not in credentials:
            return url
        username, _ = credentials.split(":", 1)
        return f"{scheme}://{username}:***@{host_part}"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
