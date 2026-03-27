import json
from datetime import date, datetime, time, timezone
from pathlib import Path
from typing import Any

from fastapi import Body, Depends, FastAPI, File, Form, Header, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse, Response

from app.auth import generate_token, verify_token
from app.config import get_settings
from app.models import (
    AdminPlaygroundQueryOut,
    AdminPlaygroundQueryRequest,
    BootResponse,
    AdminSettingsOut,
    AdminSettingsUpdate,
    CameraPresenceRequest,
    CameraPresenceResponse,
    CallLogOut,
    ChunkSearchRequest,
    ChunkSearchResponse,
    ChunkSearchResultItem,
    ControlActionOut,
    ConversationInput,
    ConversationReply,
    DashboardOverviewOut,
    EmployeeCreate,
    EmployeeOut,
    EmployeeUpdate,
    FAQCreate,
    FAQOut,
    FAQUpdate,
    FaceDetectRequest,
    FaceDetectResponse,
    FaceModelStatusOut,
    FaceProfileOut,
    FaceRegisterResponse,
    HealthReport,
    IntentType,
    KnowledgeDocumentOut,
    ProximityAutoDetectRequest,
    ProximityDetectRequest,
    ProximityDetectResponse,
    RuntimeAnalyticsOut,
    ServiceStatusPanelOut,
    SessionEndRequest,
    SessionSummary,
    StartSessionRequest,
    SystemStatus,
    VisitRequestOut,
    VisitorLogListOut,
    WhatsAppRetryStatusOut,
)
from app.orchestrator import VirtualReceptionistOrchestrator
from app.services.chunker import chunk_text, extract_text

settings = get_settings()
orchestrator = VirtualReceptionistOrchestrator(settings=settings)
app = FastAPI(title=settings.app_name, version="0.1.0")


def verify_admin_key(
    request: Request,
    x_admin_key: str = Header(default=""),
    authorization: str = Header(default=""),
) -> None:
    """Guard for admin/reset endpoints.

    Accepts either:
    - ``X-Admin-Key: <key>`` header (legacy)
    - ``Authorization: Bearer <token>`` header (JWT-style token from login)
    - Dev mode: if VR_ADMIN_API_KEY is empty, all requests are allowed.
    """
    expected = settings.admin_api_key
    if not expected:
        return  # Dev mode — no auth
    # Accept raw key in X-Admin-Key
    if x_admin_key == expected:
        return
    # Accept Bearer token issued by /admin/auth/login
    if authorization.startswith("Bearer "):
        token = authorization[7:].strip()
        if verify_token(token, expected):
            return
    raise HTTPException(status_code=403, detail="Invalid admin credentials")

BASE_DIR = Path(__file__).resolve().parent
UI_FILE = BASE_DIR / "static" / "ui.html"
ADMIN_UI_FILE = BASE_DIR / "static" / "admin.html"
ADMIN_LOGIN_FILE = BASE_DIR / "static" / "admin-login.html"


@app.on_event("startup")
async def startup_event() -> None:
    await orchestrator.boot()


@app.on_event("shutdown")
async def shutdown_event() -> None:
    await orchestrator.shutdown()


@app.get("/", include_in_schema=False)
async def root() -> FileResponse:
    return FileResponse(
        UI_FILE,
        headers={
            "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
            "Pragma": "no-cache",
            "Expires": "0",
        },
    )


@app.get("/admin", include_in_schema=False)
async def admin_panel() -> FileResponse:
    return FileResponse(ADMIN_UI_FILE)


@app.get("/admin/login", include_in_schema=False)
async def admin_login_page() -> FileResponse:
    return FileResponse(ADMIN_LOGIN_FILE)


@app.post("/admin/auth/login", include_in_schema=True, tags=["Admin Auth"])
async def admin_auth_login(payload: dict = Body(...)) -> JSONResponse:
    """Exchange admin API key for a time-limited Bearer token.

    Body: ``{"admin_key": "<key>"}}``
    Response: ``{"token": "...", "expires_at": "ISO-8601 UTC", "dev_mode": bool}``
    """
    provided_key = str(payload.get("admin_key", "")).strip()
    expected = settings.admin_api_key
    if expected and provided_key != expected:
        raise HTTPException(status_code=401, detail="Admin key salah")
    token, expires_at = generate_token(expected)
    return JSONResponse({
        "token": token,
        "expires_at": expires_at.isoformat(),
        "dev_mode": not bool(expected),
    })


@app.get("/admin/auth/verify", include_in_schema=True, tags=["Admin Auth"])
async def admin_auth_verify(_: None = Depends(verify_admin_key)) -> JSONResponse:
    """Verify that the current token / key is still valid. Returns 200 or 403."""
    return JSONResponse({"ok": True})


@app.get("/ui", include_in_schema=False)
async def test_ui() -> RedirectResponse:
    # Legacy route for old bookmarks.
    return RedirectResponse(url="/", status_code=307)


@app.post("/system/start", response_model=BootResponse, deprecated=True)
async def system_start() -> BootResponse:
    return await orchestrator.boot()


@app.get("/system/health", response_model=list[HealthReport])
async def system_health() -> list[HealthReport]:
    return await orchestrator.run_health_checks()


@app.get("/system/status", response_model=SystemStatus)
async def system_status() -> SystemStatus:
    return await orchestrator.get_status()


@app.post("/system/reset")
async def system_reset(_: None = Depends(verify_admin_key)) -> dict:
    """Force the state machine back to IDLE and clear any stuck session.
    Safe to call from the UI when detect-face / session-start keep returning 409.
    """
    await orchestrator.force_reset()
    status = await orchestrator.get_status()
    return {"ok": True, "state": status.state}


@app.post("/vision/detect-face", response_model=FaceDetectResponse)
async def detect_face(payload: FaceDetectRequest) -> FaceDetectResponse:
    try:
        return await orchestrator.detect_face(
            known_face_id=payload.known_face_id,
            frame_count=payload.frame_count,
        )
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.post("/vision/proximity-detect", response_model=ProximityDetectResponse)
async def detect_proximity(payload: ProximityDetectRequest) -> ProximityDetectResponse:
    try:
        return await orchestrator.detect_visitor_nearby(
            distance_m=payload.distance_m,
            threshold_m=payload.threshold_m,
            face_box_ratio=payload.face_box_ratio,
            box_ratio_threshold=payload.box_ratio_threshold,
            known_face_id=payload.known_face_id,
            frame_count=payload.frame_count,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/vision/proximity-detect-auto", response_model=ProximityDetectResponse)
async def detect_proximity_auto(payload: ProximityAutoDetectRequest) -> ProximityDetectResponse:
    try:
        return await orchestrator.detect_visitor_nearby_auto(
            threshold_m=payload.threshold_m,
            box_ratio_threshold=payload.box_ratio_threshold,
            sample_frames=payload.sample_frames,
            camera_index=payload.camera_index,
            known_face_id=payload.known_face_id,
            frame_count=payload.frame_count,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/vision/camera-presence", response_model=CameraPresenceResponse)
async def detect_camera_presence(payload: CameraPresenceRequest) -> CameraPresenceResponse:
    try:
        return await orchestrator.check_camera_presence(
            box_ratio_threshold=payload.box_ratio_threshold,
            sample_frames=payload.sample_frames,
            camera_index=payload.camera_index,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/session/start", response_model=FaceDetectResponse)
async def start_manual_session(payload: StartSessionRequest) -> FaceDetectResponse:
    try:
        return await orchestrator.start_manual_session(
            visitor_name=payload.visitor_name,
            recognized=payload.recognized,
        )
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.post("/conversation/input", response_model=ConversationReply)
async def conversation_input(payload: ConversationInput) -> ConversationReply:
    if not payload.text or not payload.text.strip():
        raise HTTPException(status_code=400, detail="Input tidak boleh kosong")
    try:
        return await orchestrator.process_conversation(
            session_id=payload.session_id,
            raw_input=payload.text,
        )
    except TimeoutError:
        goodbye_text = "Waktu sesi habis. Terima kasih sudah berkunjung."
        audio_path = None
        try:
            _, goodbye_text, audio_path = await orchestrator.end_session(
                session_id=payload.session_id,
                reason="timeout",
                goodbye_text=goodbye_text,
            )
        except (ValueError, Exception):
            # Session may already be ended (e.g. force_reset ran concurrently)
            pass
        return ConversationReply(
            session_id=payload.session_id,
            response=goodbye_text,
            intent=IntentType.END_SESSION,
            tts_audio_path=audio_path,
            state=(await orchestrator.get_status()).state,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/session/end", response_model=SessionSummary)
async def session_end(payload: SessionEndRequest) -> SessionSummary:
    try:
        summary, _, _ = await orchestrator.end_session(
            session_id=payload.session_id,
            reason=payload.reason,
        )
        return summary
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/session/{session_id}", response_model=SessionSummary)
async def get_session(session_id: str) -> SessionSummary:
    try:
        return await orchestrator.get_session_summary(session_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/session/{session_id}/messages")
async def get_session_messages(session_id: str):
    try:
        return await orchestrator.get_messages(session_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


# ── Audio file serving ───────────────────────────────────────────────────────

@app.get("/audio/{filename}")
async def serve_audio(filename: str) -> FileResponse:
    """Serve generated TTS audio files."""
    # Sanitise: no path traversal
    if "/" in filename or "\\" in filename or ".." in filename:
        raise HTTPException(status_code=400, detail="invalid filename")
    audio_path = Path(settings.tts_output_dir) / filename
    if not audio_path.exists():
        raise HTTPException(status_code=404, detail="audio file not found")
    return FileResponse(str(audio_path), media_type="audio/wav")


# ── Video file serving ————————————————————————————————————————————

VIDEO_DIR = BASE_DIR.parent / "Video"

@app.get("/video/{filename}")
async def serve_video(filename: str) -> FileResponse:
    """Serve video files from the Video/ directory."""
    if "/" in filename or "\\" in filename or ".." in filename:
        raise HTTPException(status_code=400, detail="invalid filename")
    video_path = VIDEO_DIR / filename
    if not video_path.exists():
        raise HTTPException(status_code=404, detail="video file not found")
    ext = filename.rsplit(".", 1)[-1].lower()
    mime = {"mp4": "video/mp4", "webm": "video/webm", "ogg": "video/ogg"}.get(ext, "video/mp4")
    return FileResponse(str(video_path), media_type=mime)


# ── Static avatar images ──────────────────────────────────────────────────────

AVATAR_DIR = BASE_DIR.parent / "assets"
_IMG_MIME = {"png": "image/png", "jpg": "image/jpeg", "jpeg": "image/jpeg",
             "gif": "image/gif", "webp": "image/webp", "svg": "image/svg+xml"}

@app.get("/static/avatar/{filename}")
async def serve_avatar_image(filename: str) -> FileResponse:
    """Serve avatar state images from the assets/ folder."""
    if "/" in filename or "\\" in filename or ".." in filename:
        raise HTTPException(status_code=400, detail="invalid filename")
    path = AVATAR_DIR / filename
    if not path.exists():
        raise HTTPException(status_code=404, detail="avatar image not found")
    ext = filename.rsplit(".", 1)[-1].lower()
    return FileResponse(str(path), media_type=_IMG_MIME.get(ext, "image/png"))


@app.get("/admin/face-sample")
async def serve_face_sample(file_path: str) -> FileResponse:
    if not file_path or ".." in file_path:
        raise HTTPException(status_code=400, detail="invalid face sample path")
    root = Path(settings.face_registry_dir).resolve()
    path = Path(file_path)
    if not path.is_absolute():
        path = (Path.cwd() / path).resolve()
    else:
        path = path.resolve()
    if root not in path.parents:
        raise HTTPException(status_code=403, detail="face sample path forbidden")
    if not path.exists():
        raise HTTPException(status_code=404, detail="face sample not found")
    ext = path.suffix.lower().lstrip(".")
    if ext not in _IMG_MIME:
        raise HTTPException(status_code=400, detail="unsupported face sample format")
    return FileResponse(str(path), media_type=_IMG_MIME.get(ext, "image/png"))


@app.post("/admin/faces", response_model=FaceRegisterResponse, status_code=201)
async def admin_faces_register(
    display_name: str = Form(...),
    files: list[UploadFile] = File(..., description="1-30 foto wajah"),
    _: None = Depends(verify_admin_key),
) -> FaceRegisterResponse:
    if len(files) < 1 or len(files) > 30:
        raise HTTPException(status_code=400, detail="Jumlah foto harus 1 sampai 30 file")

    uploads: list[tuple[str, bytes]] = []
    for item in files:
        raw = await item.read()
        if not raw:
            raise HTTPException(status_code=400, detail="Ada file foto kosong")
        uploads.append((item.filename or "face.jpg", raw))

    try:
        return await orchestrator.register_face_profile(display_name=display_name, uploads=uploads)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/admin/faces", response_model=list[FaceProfileOut])
async def admin_faces_list(_: None = Depends(verify_admin_key)) -> list[FaceProfileOut]:
    return await orchestrator.list_face_profiles()


@app.put("/admin/faces/{profile_id}", response_model=FaceProfileOut)
async def admin_faces_rename(
    profile_id: str,
    payload: dict = Body(...),
    _: None = Depends(verify_admin_key),
) -> FaceProfileOut:
    display_name = str(payload.get("display_name", "")).strip()
    if not display_name:
        raise HTTPException(status_code=422, detail="display_name wajib diisi")
    try:
        return await orchestrator.rename_face_profile(profile_id=profile_id, display_name=display_name)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.delete("/admin/faces/{profile_id}", status_code=204)
async def admin_faces_delete(profile_id: str, _: None = Depends(verify_admin_key)) -> Response:
    try:
        await orchestrator.delete_face_profile(profile_id)
        return Response(status_code=204)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/admin/faces/model-status", response_model=FaceModelStatusOut)
async def admin_faces_model_status(_: None = Depends(verify_admin_key)) -> FaceModelStatusOut:
    return await orchestrator.get_face_model_status()


@app.post("/admin/faces/retrain", response_model=FaceModelStatusOut)
async def admin_faces_retrain(_: None = Depends(verify_admin_key)) -> FaceModelStatusOut:
    return await orchestrator.retrain_face_model()


@app.get("/admin/call-logs", response_model=list[CallLogOut])
async def admin_call_logs(limit: int = 50, _: None = Depends(verify_admin_key)) -> list[CallLogOut]:
    records = await orchestrator.db.list_call_logs(limit=limit)
    return [CallLogOut(**record) for record in records]


@app.get("/admin/visit-requests", response_model=list[VisitRequestOut])
async def admin_visit_requests(limit: int = 100, _: None = Depends(verify_admin_key)) -> list[VisitRequestOut]:
    return await orchestrator.list_visit_requests(limit=limit)


@app.get("/admin/employees", response_model=list[EmployeeOut])
async def admin_employees_list(
    active_only: bool = False,
    _: None = Depends(verify_admin_key),
) -> list[EmployeeOut]:
    return await orchestrator.list_employees(active_only=active_only)


@app.post("/admin/employees", response_model=EmployeeOut, status_code=201)
async def admin_employees_create(
    payload: EmployeeCreate,
    _: None = Depends(verify_admin_key),
) -> EmployeeOut:
    return await orchestrator.create_employee(
        display_name=payload.display_name.strip(),
        department=payload.department.strip(),
        whatsapp_number=payload.whatsapp_number.strip(),
        is_active=payload.is_active,
    )


@app.put("/admin/employees/{employee_id}", response_model=EmployeeOut)
async def admin_employees_update(
    employee_id: str,
    payload: EmployeeUpdate,
    _: None = Depends(verify_admin_key),
) -> EmployeeOut:
    try:
        return await orchestrator.update_employee(
            employee_id=employee_id,
            display_name=payload.display_name.strip() if payload.display_name is not None else None,
            department=payload.department.strip() if payload.department is not None else None,
            whatsapp_number=payload.whatsapp_number.strip() if payload.whatsapp_number is not None else None,
            is_active=payload.is_active,
        )
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.delete("/admin/employees/{employee_id}", status_code=204)
async def admin_employees_delete(employee_id: str, _: None = Depends(verify_admin_key)) -> Response:
    try:
        await orchestrator.delete_employee(employee_id)
        return Response(status_code=204)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/admin/faqs", response_model=list[FAQOut])
async def admin_faqs_list(
    active_only: bool = False,
    _: None = Depends(verify_admin_key),
) -> list[FAQOut]:
    rows = await orchestrator.db.list_faqs(active_only=active_only)
    return [_faq_out_from_row(row) for row in rows]


@app.post("/admin/faqs", response_model=FAQOut, status_code=201)
async def admin_faqs_create(
    payload: FAQCreate,
    _: None = Depends(verify_admin_key),
) -> FAQOut:
    row = await orchestrator.db.add_faq(
        question=payload.question.strip(),
        answer=payload.answer.strip(),
        keywords=_normalize_keyword_items(payload.keywords),
        is_active=payload.is_active,
    )
    await orchestrator.reload_knowledge_chunks()
    return _faq_out_from_row(row)


@app.put("/admin/faqs/{faq_id}", response_model=FAQOut)
async def admin_faqs_update(
    faq_id: int,
    payload: FAQUpdate,
    _: None = Depends(verify_admin_key),
) -> FAQOut:
    if (
        payload.question is None
        and payload.answer is None
        and payload.keywords is None
        and payload.is_active is None
    ):
        raise HTTPException(status_code=422, detail="Tidak ada field yang diubah")
    try:
        row = await orchestrator.db.update_faq(
            faq_id=int(faq_id),
            question=payload.question.strip() if payload.question is not None else None,
            answer=payload.answer.strip() if payload.answer is not None else None,
            keywords=_normalize_keyword_items(payload.keywords) if payload.keywords is not None else None,
            is_active=payload.is_active,
        )
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    await orchestrator.reload_knowledge_chunks()
    return _faq_out_from_row(row)


@app.delete("/admin/faqs/{faq_id}", status_code=204)
async def admin_faqs_delete(
    faq_id: int,
    _: None = Depends(verify_admin_key),
) -> Response:
    try:
        await orchestrator.db.delete_faq(int(faq_id))
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    await orchestrator.reload_knowledge_chunks()
    return Response(status_code=204)


@app.post("/admin/test-mode/backup-clear")
async def admin_test_mode_backup_clear(_: None = Depends(verify_admin_key)) -> dict:
    before_docs = await orchestrator.db.list_documents()
    before_faqs = await orchestrator.db.list_faqs(active_only=False)
    snapshot_payload = await _collect_knowledge_faq_snapshot()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    snapshot_path = _test_mode_backups_dir() / f"test_mode_snapshot_{stamp}.json"
    snapshot_path.write_text(
        json.dumps(snapshot_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    deleted_docs, deleted_faqs = await _clear_knowledge_faq_data()
    after_docs = await orchestrator.db.list_documents()
    after_faqs = await orchestrator.db.list_faqs(active_only=False)
    return {
        "ok": True,
        "snapshot_file": str(snapshot_path),
        "before": {"documents": len(before_docs), "faqs": len(before_faqs)},
        "deleted": {"documents": deleted_docs, "faqs": deleted_faqs},
        "after": {"documents": len(after_docs), "faqs": len(after_faqs)},
    }


@app.post("/admin/test-mode/restore")
async def admin_test_mode_restore(
    payload: dict = Body(default={}),
    _: None = Depends(verify_admin_key),
) -> dict:
    requested_file = str(payload.get("snapshot_file", "")).strip()
    if requested_file:
        snapshot_path = Path(requested_file)
        if not snapshot_path.is_absolute():
            snapshot_path = (_test_mode_backups_dir() / snapshot_path).resolve()
    else:
        latest = _latest_test_mode_snapshot()
        if latest is None:
            raise HTTPException(status_code=404, detail="Snapshot test mode tidak ditemukan")
        snapshot_path = latest.resolve()

    if not snapshot_path.exists():
        raise HTTPException(status_code=404, detail="File snapshot tidak ditemukan")

    backup_root = _test_mode_backups_dir().resolve()
    if backup_root not in snapshot_path.parents and snapshot_path != backup_root:
        raise HTTPException(status_code=403, detail="Path snapshot tidak diizinkan")

    try:
        payload_text = snapshot_path.read_text(encoding="utf-8")
        snapshot_payload = json.loads(payload_text)
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Snapshot tidak valid: {exc}") from exc

    await _clear_knowledge_faq_data()
    restored_docs, restored_faqs = await _restore_knowledge_faq_snapshot(snapshot_payload)
    docs_after = await orchestrator.db.list_documents()
    faqs_after = await orchestrator.db.list_faqs(active_only=False)
    return {
        "ok": True,
        "snapshot_file": str(snapshot_path),
        "restored": {"documents": restored_docs, "faqs": restored_faqs},
        "after": {"documents": len(docs_after), "faqs": len(faqs_after)},
    }


@app.get("/admin/dashboard/overview", response_model=DashboardOverviewOut)
async def admin_dashboard_overview(_: None = Depends(verify_admin_key)) -> DashboardOverviewOut:
    return await orchestrator.get_dashboard_overview()


@app.get("/admin/analytics/runtime", response_model=RuntimeAnalyticsOut)
async def admin_runtime_analytics(_: None = Depends(verify_admin_key)) -> RuntimeAnalyticsOut:
    return orchestrator.get_runtime_analytics()


@app.post("/admin/playground/query", response_model=AdminPlaygroundQueryOut)
async def admin_playground_query(
    payload: AdminPlaygroundQueryRequest,
    _: None = Depends(verify_admin_key),
) -> AdminPlaygroundQueryOut:
    try:
        return await orchestrator.inspect_playground_query(
            query=payload.query,
            session_id=payload.session_id,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.get("/admin/visitor-logs", response_model=VisitorLogListOut)
async def admin_visitor_logs(
    date_from: date | None = None,
    date_to: date | None = None,
    limit: int = 100,
    _: None = Depends(verify_admin_key),
) -> VisitorLogListOut:
    start_at = (
        datetime.combine(date_from, time.min).replace(tzinfo=timezone.utc)
        if date_from is not None
        else None
    )
    end_at = (
        datetime.combine(date_to, time.max).replace(tzinfo=timezone.utc)
        if date_to is not None
        else None
    )
    return await orchestrator.list_visitor_logs(date_from=start_at, date_to=end_at, limit=limit)


@app.get("/admin/services/status", response_model=ServiceStatusPanelOut)
async def admin_services_status(_: None = Depends(verify_admin_key)) -> ServiceStatusPanelOut:
    return await orchestrator.get_service_status_panel()


@app.get("/admin/whatsapp/retry-status", response_model=WhatsAppRetryStatusOut)
async def admin_whatsapp_retry_status(_: None = Depends(verify_admin_key)) -> WhatsAppRetryStatusOut:
    return orchestrator.get_whatsapp_retry_status()


@app.post("/admin/whatsapp/retry-now", response_model=WhatsAppRetryStatusOut)
async def admin_whatsapp_retry_now(_: None = Depends(verify_admin_key)) -> WhatsAppRetryStatusOut:
    return await orchestrator.run_whatsapp_retry_now()


@app.get("/admin/metrics/fastpath")
async def admin_fastpath_metrics(_: None = Depends(verify_admin_key)) -> dict:
    return orchestrator.get_fastpath_metrics()


@app.get("/admin/settings", response_model=AdminSettingsOut)
async def admin_settings_get(_: None = Depends(verify_admin_key)) -> AdminSettingsOut:
    return orchestrator.get_admin_settings()


@app.put("/admin/settings", response_model=AdminSettingsOut)
async def admin_settings_update(
    payload: AdminSettingsUpdate,
    _: None = Depends(verify_admin_key),
) -> AdminSettingsOut:
    try:
        return orchestrator.update_admin_settings(payload)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/admin/control/{action}", response_model=ControlActionOut)
async def admin_control_action(action: str, _: None = Depends(verify_admin_key)) -> ControlActionOut:
    try:
        return await orchestrator.run_control_action(action)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


# ── Admin: Document Upload & Chunking ───────────────────────────────────────

_ALLOWED_MIME = {
    "application/pdf",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    "text/plain",
}
_MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB


def _normalize_optional_text(value: str | None) -> str | None:
    normalized = str(value or "").strip()
    return normalized or None


def _parse_tags(value: str | None) -> list[str]:
    if not value:
        return []
    seen: set[str] = set()
    tags: list[str] = []
    for raw_tag in str(value).split(","):
        tag = raw_tag.strip()
        if not tag:
            continue
        lowered = tag.lower()
        if lowered in seen:
            continue
        seen.add(lowered)
        tags.append(tag)
    return tags


def _normalize_keyword_items(values: list[str] | None) -> list[str]:
    if not values:
        return []
    seen: set[str] = set()
    keywords: list[str] = []
    for raw_item in values:
        item = str(raw_item).strip()
        if not item:
            continue
        lowered = item.lower()
        if lowered in seen:
            continue
        seen.add(lowered)
        keywords.append(item)
    return keywords


def _faq_out_from_row(row: dict) -> FAQOut:
    return FAQOut(
        faq_id=int(row["faq_id"]),
        question=str(row.get("question", "")),
        answer=str(row.get("answer", "")),
        keywords=[str(item) for item in (row.get("keywords") or [])],
        is_active=bool(row.get("is_active", True)),
        created_at=str(row.get("created_at", "")),
        updated_at=str(row.get("updated_at", "")),
    )


def _test_mode_backups_dir() -> Path:
    backup_dir = BASE_DIR.parent / "data" / "backups"
    backup_dir.mkdir(parents=True, exist_ok=True)
    return backup_dir


def _latest_test_mode_snapshot() -> Path | None:
    candidates = sorted(
        _test_mode_backups_dir().glob("test_mode_snapshot_*.json"),
        key=lambda item: item.stat().st_mtime,
        reverse=True,
    )
    return candidates[0] if candidates else None


async def _collect_knowledge_faq_snapshot() -> dict[str, Any]:
    docs = await orchestrator.db.list_documents()
    chunks = await orchestrator.db.get_all_chunks()
    faqs = await orchestrator.db.list_faqs(active_only=False)

    chunks_by_doc: dict[str, list[dict[str, Any]]] = {}
    for _chunk_id, doc_id, _doc_name, content, chunk_index in chunks:
        key = str(int(doc_id))
        chunks_by_doc.setdefault(key, []).append(
            {
                "chunk_index": int(chunk_index),
                "content": str(content),
            }
        )
    for key in chunks_by_doc:
        chunks_by_doc[key].sort(key=lambda item: int(item["chunk_index"]))

    return {
        "exported_at": datetime.now(timezone.utc).isoformat(),
        "documents": docs,
        "chunks_by_doc": chunks_by_doc,
        "faqs": faqs,
    }


async def _clear_knowledge_faq_data() -> tuple[int, int]:
    docs = await orchestrator.db.list_documents()
    faqs = await orchestrator.db.list_faqs(active_only=False)
    for doc in docs:
        await orchestrator.db.delete_document(int(doc["doc_id"]))
    for faq in faqs:
        await orchestrator.db.delete_faq(int(faq["faq_id"]))
    await orchestrator.reload_knowledge_chunks()
    return len(docs), len(faqs)


async def _restore_knowledge_faq_snapshot(snapshot_payload: dict[str, Any]) -> tuple[int, int]:
    restored_docs = 0
    restored_faqs = 0

    docs = list(snapshot_payload.get("documents") or [])
    chunks_by_doc = snapshot_payload.get("chunks_by_doc") or {}
    faqs = list(snapshot_payload.get("faqs") or [])

    for doc in docs:
        old_doc_id = str(int(doc.get("doc_id", 0)))
        new_doc_id = await orchestrator.db.add_document(
            name=str(doc.get("name", "")).strip() or "knowledge_restored",
            source=str(doc.get("source", "")).strip() or "restored.txt",
            mime_type=str(doc.get("mime_type", "text/plain")).strip() or "text/plain",
            category=_normalize_optional_text(str(doc.get("category") or "")),
            department=_normalize_optional_text(str(doc.get("department") or "")),
            floor=_normalize_optional_text(str(doc.get("floor") or "")),
            tags=[str(tag).strip() for tag in (doc.get("tags") or []) if str(tag).strip()],
        )
        doc_chunks = list(chunks_by_doc.get(old_doc_id) or [])
        doc_chunks.sort(key=lambda item: int(item.get("chunk_index", 0)))
        for chunk in doc_chunks:
            await orchestrator.db.add_chunk(
                doc_id=new_doc_id,
                chunk_index=int(chunk.get("chunk_index", 0)),
                content=str(chunk.get("content", "")),
            )
        restored_docs += 1

    for faq in faqs:
        await orchestrator.db.add_faq(
            question=str(faq.get("question", "")).strip(),
            answer=str(faq.get("answer", "")).strip(),
            keywords=[str(item).strip() for item in (faq.get("keywords") or []) if str(item).strip()],
            is_active=bool(faq.get("is_active", True)),
        )
        restored_faqs += 1

    await orchestrator.reload_knowledge_chunks()
    return restored_docs, restored_faqs


async def _ingest_document_bytes(
    *,
    filename: str,
    mime_type: str,
    data: bytes,
    category: str | None = None,
    department: str | None = None,
    floor: str | None = None,
    tags: list[str] | None = None,
    reload_index: bool = True,
) -> KnowledgeDocumentOut:
    if len(data) > _MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail=f"File too large (max 10 MB): {filename}")

    try:
        text = extract_text(filename, data)
    except RuntimeError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    if len(text.strip()) < 10:
        raise HTTPException(status_code=422, detail=f"Dokumen kosong/tidak terbaca: {filename}")

    chunks = chunk_text(text)
    if not chunks:
        raise HTTPException(status_code=422, detail=f"Tidak ada konten yang dapat di-chunk: {filename}")

    doc_name = Path(filename).stem
    normalized_tags = [str(tag).strip() for tag in (tags or []) if str(tag).strip()]
    doc_id = await orchestrator.db.add_document(
        doc_name,
        filename,
        mime_type,
        category=category,
        department=department,
        floor=floor,
        tags=normalized_tags,
    )
    for chunk in chunks:
        await orchestrator.db.add_chunk(doc_id, chunk.index, chunk.content)

    try:
        await orchestrator.index_document_embeddings(doc_id=doc_id, batch_limit=len(chunks))
    except Exception:
        pass

    if reload_index:
        await orchestrator.reload_knowledge_chunks()

    return KnowledgeDocumentOut(
        doc_id=doc_id,
        name=doc_name,
        source=filename,
        mime_type=mime_type,
        total_chunks=len(chunks),
        created_at="",
        category=category,
        department=department,
        floor=floor,
        tags=normalized_tags,
    )


@app.post("/admin/documents", response_model=KnowledgeDocumentOut, status_code=201)
async def upload_document(
    category: str | None = Form(default=None),
    department: str | None = Form(default=None),
    floor: str | None = Form(default=None),
    tags: str | None = Form(default=None, description="Comma-separated tags"),
    file: UploadFile = File(..., description="PDF, DOCX, or TXT up to 10 MB"),
    _: None = Depends(verify_admin_key),
) -> KnowledgeDocumentOut:
    """Upload a document, chunk it, store in DB, and rebuild BM25 index."""
    data = await file.read()
    filename = file.filename or "document.txt"
    mime_type = file.content_type or "text/plain"
    return await _ingest_document_bytes(
        filename=filename,
        mime_type=mime_type,
        data=data,
        category=_normalize_optional_text(category),
        department=_normalize_optional_text(department),
        floor=_normalize_optional_text(floor),
        tags=_parse_tags(tags),
        reload_index=True,
    )


@app.post("/admin/documents/import-local")
async def import_local_documents(
    pattern: str = "knowledge_*.txt",
    overwrite: bool = False,
    category: str | None = None,
    department: str | None = None,
    floor: str | None = None,
    tags: str | None = None,
    _: None = Depends(verify_admin_key),
) -> dict:
    data_dir = BASE_DIR.parent / "data"
    if not data_dir.exists():
        raise HTTPException(status_code=404, detail="Folder data tidak ditemukan")

    files = [path for path in sorted(data_dir.glob(pattern)) if path.is_file()]
    if not files:
        return {
            "ok": True,
            "imported": 0,
            "skipped": 0,
            "replaced": 0,
            "pattern": pattern,
            "detail": "Tidak ada file yang cocok",
        }

    docs = await orchestrator.db.list_documents()
    source_to_doc_id = {str(doc.get("source", "")): int(doc["doc_id"]) for doc in docs}

    imported: list[str] = []
    skipped: list[str] = []
    replaced: list[str] = []

    for path in files:
        source = path.name
        existing_doc_id = source_to_doc_id.get(source)
        if existing_doc_id is not None:
            if not overwrite:
                skipped.append(source)
                continue
            await orchestrator.db.delete_document(existing_doc_id)
            replaced.append(source)

        data = path.read_bytes()
        await _ingest_document_bytes(
            filename=source,
            mime_type="text/plain",
            data=data,
            category=_normalize_optional_text(category),
            department=_normalize_optional_text(department),
            floor=_normalize_optional_text(floor),
            tags=_parse_tags(tags),
            reload_index=False,
        )
        imported.append(source)

    await orchestrator.reload_knowledge_chunks()
    orchestrator.llm.clear_cache()
    orchestrator.fast_path.clear_retrieval_cache()

    return {
        "ok": True,
        "imported": len(imported),
        "skipped": len(skipped),
        "replaced": len(replaced),
        "pattern": pattern,
        "imported_files": imported,
        "skipped_files": skipped,
        "replaced_files": replaced,
    }


@app.get("/admin/documents", response_model=list[KnowledgeDocumentOut])
async def list_documents(_: None = Depends(verify_admin_key)) -> list[KnowledgeDocumentOut]:
    docs = await orchestrator.db.list_documents()
    return [
        KnowledgeDocumentOut(
            doc_id=d["doc_id"],
            name=d["name"],
            source=d["source"],
            mime_type=d["mime_type"],
            total_chunks=d["total_chunks"],
            created_at=d["created_at"],
            category=d.get("category"),
            department=d.get("department"),
            floor=d.get("floor"),
            tags=list(d.get("tags") or []),
        )
        for d in docs
    ]


@app.get("/admin/documents/{doc_id}/preview")
async def preview_document(
    doc_id: int,
    limit_chunks: int = 3,
    _: None = Depends(verify_admin_key),
) -> dict:
    previews = await orchestrator.db.get_document_preview(doc_id=doc_id, limit_chunks=limit_chunks)
    if not previews:
        return {"doc_id": doc_id, "preview_chunks": []}
    return {"doc_id": doc_id, "preview_chunks": previews}


@app.delete("/admin/documents/{doc_id}", status_code=204)
async def delete_document(doc_id: int, _: None = Depends(verify_admin_key)) -> Response:
    await orchestrator.db.delete_document(doc_id)
    await orchestrator.reload_knowledge_chunks()
    orchestrator.llm.clear_cache()  # [E3] invalidate stale LLM cache after document delete
    return Response(status_code=204)


# ── Knowledge Search (BM25) ────────────────────────────────────────────────

@app.post("/knowledge/search", response_model=ChunkSearchResponse)
async def knowledge_search(payload: ChunkSearchRequest) -> ChunkSearchResponse:
    """Hybrid search over uploaded document chunks (vector + BM25 fallback)."""
    results = await orchestrator.search_knowledge(payload.query, top_k=payload.top_k)
    items = [
        ChunkSearchResultItem(
            chunk_id=chunk_id,
            doc_name=doc_name,
            content=content,
            score=score,
            similarity=score if method == "vector" else None,
            retrieval_method=method,
        )
        for chunk_id, doc_name, content, score, method in results
    ]
    return ChunkSearchResponse(query=payload.query, results=items, total=len(items))
