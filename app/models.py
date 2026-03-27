from datetime import datetime
from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field


class KioskState(str, Enum):
    BOOTING = "BOOTING"
    IDLE = "IDLE"
    PROXIMITY_DETECTED = "PROXIMITY_DETECTED"
    FACE_SCANNING = "FACE_SCANNING"
    GREETING = "GREETING"
    FACE_DETECTED = "FACE_DETECTED"
    CONVERSING = "CONVERSING"
    PROCESSING_ACTION = "PROCESSING_ACTION"
    SESSION_END = "SESSION_END"


class FaceRecognitionStatus(str, Enum):
    RECOGNIZED = "recognized"
    UNCERTAIN = "uncertain"
    UNKNOWN = "unknown"


class IntentType(str, Enum):
    REQUEST_CONTACT_EMPLOYEE = "request_contact_employee"
    REQUEST_GENERAL_INFO = "request_general_info"
    FOLLOW_UP_LOCATION = "follow_up_location"
    END_SESSION = "end_session"
    SUMMARIZE_LAST = "summarize_last"
    NONE = "none"


class Role(str, Enum):
    USER = "user"
    ASSISTANT = "assistant"
    SYSTEM = "system"


class HealthReport(BaseModel):
    service: str
    ok: bool
    detail: str
    critical: bool = False


class BootResponse(BaseModel):
    state: KioskState
    fallback_mode: bool
    services: list[HealthReport]
    message: str


class FaceDetectRequest(BaseModel):
    known_face_id: Optional[str] = Field(
        default=None,
        description="Simulated known face ID for local testing.",
    )
    frame_count: int = Field(
        default=5,
        ge=1,
        le=10,
        description="How many frames should be sampled before matching.",
    )


class FaceDetectResponse(BaseModel):
    session_id: str
    recognized: bool
    visitor_name: str
    recognition_status: FaceRecognitionStatus = FaceRecognitionStatus.UNKNOWN
    confidence: Optional[float] = None
    greeting: str
    tts_audio_path: Optional[str] = None
    state: KioskState


class ProximityDetectRequest(BaseModel):
    distance_m: float = Field(
        default=0.8,
        ge=0.0,
        le=10.0,
        description="Detected visitor distance in meters.",
    )
    threshold_m: float = Field(
        default=1.0,
        gt=0.0,
        le=10.0,
        description="Maximum distance to trigger auto-greeting.",
    )
    face_box_ratio: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Optional face bounding box area ratio as proximity proxy.",
    )
    box_ratio_threshold: float = Field(
        default=0.08,
        ge=0.0,
        le=1.0,
        description="Trigger threshold when using face_box_ratio proxy.",
    )
    known_face_id: Optional[str] = Field(
        default=None,
        description="Simulated known face ID for local testing.",
    )
    frame_count: int = Field(
        default=5,
        ge=1,
        le=10,
        description="How many frames should be sampled before matching.",
    )


class ProximityAutoDetectRequest(BaseModel):
    threshold_m: float = Field(
        default=1.0,
        gt=0.0,
        le=10.0,
        description="Virtual distance threshold for the downstream state flow.",
    )
    box_ratio_threshold: float = Field(
        default=0.08,
        ge=0.0,
        le=1.0,
        description="Minimum face box ratio to treat as near (roughly <= 1m).",
    )
    sample_frames: int = Field(
        default=3,
        ge=1,
        le=8,
        description="How many camera frames to sample for proximity detection.",
    )
    camera_index: int = Field(
        default=0,
        ge=0,
        le=10,
        description="Webcam index for OpenCV capture.",
    )
    known_face_id: Optional[str] = Field(
        default=None,
        description="Optional simulated face-id for local testing recognition path.",
    )
    frame_count: int = Field(
        default=5,
        ge=1,
        le=10,
        description="How many frames should be sampled before matching.",
    )


class ProximityDetectResponse(BaseModel):
    detected: bool
    within_range: bool
    distance_m: float
    threshold_m: float
    session_started: bool
    message: str
    face_result: Optional[FaceDetectResponse] = None


class CameraPresenceRequest(BaseModel):
    box_ratio_threshold: float = Field(
        default=0.08,
        ge=0.0,
        le=1.0,
        description="Minimum face box ratio to treat camera as occupied.",
    )
    sample_frames: int = Field(
        default=1,
        ge=1,
        le=6,
        description="How many camera frames to sample for presence check.",
    )
    camera_index: int = Field(
        default=0,
        ge=0,
        le=10,
        description="Webcam index for OpenCV capture.",
    )


class CameraPresenceResponse(BaseModel):
    present: bool
    face_box_ratio: Optional[float] = None
    box_ratio_threshold: float
    message: str


class StartSessionRequest(BaseModel):
    visitor_name: str = "Visitor"
    recognized: bool = False


class ConversationInput(BaseModel):
    session_id: str
    text: str = Field(min_length=1, max_length=1500)


class ConversationReply(BaseModel):
    session_id: str
    response: str
    intent: IntentType
    target_employee: Optional[str] = None
    action_status: Optional[str] = None
    tts_audio_path: Optional[str] = None
    state: KioskState


class SessionEndRequest(BaseModel):
    session_id: str
    reason: str = "user_requested"


class SessionSummary(BaseModel):
    session_id: str
    visitor_name: str
    recognized: bool
    started_at: datetime
    ended_at: Optional[datetime]
    reason: Optional[str] = None


class MessageRecord(BaseModel):
    message_id: str
    session_id: str
    role: Role
    content: str
    created_at: datetime


class SessionRecord(BaseModel):
    session_id: str
    visitor_name: str
    recognized: bool
    started_at: datetime
    ended_at: Optional[datetime] = None
    last_activity: datetime
    reason: Optional[str] = None


class IntentOutput(BaseModel):
    response: str
    intent: IntentType
    target_employee: Optional[str] = None


class SystemStatus(BaseModel):
    state: KioskState
    fallback_mode: bool
    active_session_id: Optional[str] = None
    total_sessions: int


class CallLogOut(BaseModel):
    session_id: str
    visitor_name: str
    employee_name: str
    status: str
    detail: str
    created_at: str


class EmployeeCreate(BaseModel):
    display_name: str = Field(min_length=2, max_length=120)
    department: str = Field(min_length=2, max_length=80)
    whatsapp_number: str = Field(min_length=8, max_length=24)
    is_active: bool = True


class EmployeeUpdate(BaseModel):
    display_name: Optional[str] = Field(default=None, min_length=2, max_length=120)
    department: Optional[str] = Field(default=None, min_length=2, max_length=80)
    whatsapp_number: Optional[str] = Field(default=None, min_length=8, max_length=24)
    is_active: Optional[bool] = None


class EmployeeOut(BaseModel):
    employee_id: str
    display_name: str
    department: str
    whatsapp_number: str
    is_active: bool
    created_at: str
    updated_at: str


class FAQCreate(BaseModel):
    question: str = Field(min_length=3, max_length=500)
    answer: str = Field(min_length=2, max_length=4000)
    keywords: list[str] = Field(default_factory=list)
    is_active: bool = True


class FAQUpdate(BaseModel):
    question: Optional[str] = Field(default=None, min_length=3, max_length=500)
    answer: Optional[str] = Field(default=None, min_length=2, max_length=4000)
    keywords: Optional[list[str]] = None
    is_active: Optional[bool] = None


class FAQOut(BaseModel):
    faq_id: int
    question: str
    answer: str
    keywords: list[str] = Field(default_factory=list)
    is_active: bool
    created_at: str
    updated_at: str


class VisitRequestOut(BaseModel):
    request_id: str
    session_id: str
    employee_name: str
    department: Optional[str] = None
    appointment_status: Optional[str] = None
    visitor_name: str
    visitor_phone: str
    visitor_company: Optional[str] = None
    visit_purpose: str
    wa_status: str
    wa_detail: str
    created_at: str


# —— Face Registry Admin Models ——————————————————————————————————————————————

class FaceSampleOut(BaseModel):
    sample_id: str
    profile_id: str
    file_path: str
    created_at: str


class FaceProfileOut(BaseModel):
    profile_id: str
    display_name: str
    is_active: bool
    sample_count: int
    created_at: str
    updated_at: str
    preview_image_path: Optional[str] = None


class FaceRegisterResponse(BaseModel):
    profile: FaceProfileOut
    samples: list[FaceSampleOut]
    total_uploaded: int
    stored_samples: int
    duplicate_samples: int
    message: str


class FaceModelStatusOut(BaseModel):
    model_loaded: bool
    profile_count: int
    training_vector_count: int
    recognition_enabled: bool
    message: str


# ── Document Chunking Models ─────────────────────────────────────────────────

class KnowledgeDocumentOut(BaseModel):
    doc_id: int
    name: str
    source: str
    mime_type: str
    total_chunks: int
    created_at: str
    category: Optional[str] = None
    department: Optional[str] = None
    floor: Optional[str] = None
    tags: list[str] = Field(default_factory=list)


class ChunkSearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=500)
    top_k: int = Field(default=3, ge=1, le=10)


class ChunkSearchResultItem(BaseModel):
    chunk_id: int
    doc_name: str
    content: str
    score: float
    similarity: Optional[float] = None
    retrieval_method: Optional[str] = None


class ChunkSearchResponse(BaseModel):
    query: str
    results: list[ChunkSearchResultItem]
    total: int


class DashboardTrendPoint(BaseModel):
    date: str
    total_visitors: int
    recognized_visitors: int
    unknown_visitors: int


class DashboardOverviewOut(BaseModel):
    total_visitors_today: int
    recognized_today: int
    unknown_today: int
    active_session: bool
    system_state: KioskState
    total_sessions: int
    usage_last_7_days: list[DashboardTrendPoint]


class AnalyticsCountOut(BaseModel):
    name: str
    count: int


class RuntimeAnalyticsEventOut(BaseModel):
    timestamp: str
    event_type: str
    session_id: Optional[str] = None
    name: str
    status: Optional[str] = None
    latency_ms: Optional[float] = None
    detail: Optional[str] = None


class WhatsAppRetryStatusOut(BaseModel):
    enabled: bool
    worker_running: bool
    pending: int
    in_flight: int
    total_enqueued: int
    total_processed: int
    total_success: int
    total_failed: int


class RuntimeAnalyticsOut(BaseModel):
    intents_last_hour: list[AnalyticsCountOut]
    retrieval_methods_last_hour: list[AnalyticsCountOut]
    action_statuses_last_hour: list[AnalyticsCountOut]
    recent_events: list[RuntimeAnalyticsEventOut]
    whatsapp_retry: WhatsAppRetryStatusOut


class AdminPlaygroundQueryRequest(BaseModel):
    query: str = Field(min_length=1, max_length=500)
    session_id: Optional[str] = None


class AdminPlaygroundRetrievalItem(BaseModel):
    chunk_id: int
    doc_name: str
    score: float
    retrieval_method: str
    preview: str


class AdminPlaygroundQueryOut(BaseModel):
    session_id: str
    query: str
    normalized_query: str
    intent_category: str
    intent_confidence: float
    intent_method: str
    entities: list[str]
    resolved_query: str
    info_query: bool
    in_scope: bool
    company_query: bool
    use_knowledge_direct: bool
    use_fallback: bool
    ask_clarification: bool
    clarification_response: Optional[str] = None
    fallback_response: Optional[str] = None
    llm_required: bool = False
    preview_response: Optional[str] = None
    knowledge_context: Optional[str] = None
    retrieval_results: list[AdminPlaygroundRetrievalItem] = Field(default_factory=list)


class VisitorLogOut(BaseModel):
    session_id: str
    started_at: str
    ended_at: Optional[str] = None
    visitor_name: str
    face_status: str
    first_question: str
    last_response: str
    interaction_seconds: int
    reason: Optional[str] = None


class VisitorLogListOut(BaseModel):
    total: int
    items: list[VisitorLogOut]


class ServiceStatusOut(BaseModel):
    service: str
    status: str
    detail: str
    critical: bool = False


class ServiceStatusPanelOut(BaseModel):
    state: KioskState
    fallback_mode: bool
    services: list[ServiceStatusOut]


class AdminSettingsOut(BaseModel):
    face_recognition_enabled: bool
    face_match_threshold: float
    face_uncertain_threshold: float
    session_timeout_seconds: int
    greeting_guest_template: str
    greeting_recognized_template: str
    system_language: str


class AdminSettingsUpdate(BaseModel):
    face_recognition_enabled: Optional[bool] = None
    face_match_threshold: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    face_uncertain_threshold: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    session_timeout_seconds: Optional[int] = Field(default=None, ge=15, le=3600)
    greeting_guest_template: Optional[str] = Field(default=None, min_length=8, max_length=400)
    greeting_recognized_template: Optional[str] = Field(default=None, min_length=8, max_length=400)
    system_language: Optional[str] = Field(default=None, min_length=2, max_length=20)


class ControlActionOut(BaseModel):
    action: str
    ok: bool
    message: str
    detail: Optional[str] = None
