# Virtual Receptionist - Workflow and Architecture

**Project:** Virtual Receptionist Kiosk PT Akebono Brake Astra Indonesia  
**Last Updated:** 2026-03-26  
**Build Status:** active development with production-oriented architecture

---

## 1. System Summary

This project is no longer just a chatbot with a UI. The codebase already follows the shape of a local/on-prem AI receptionist system:

- visitor detection and face recognition
- controlled session lifecycle
- intent classification and memory
- deterministic shortcut responses
- hybrid knowledge retrieval
- optional LLM reasoning
- guided employee visit flow
- employee contact and retry handling
- admin dashboard and operational endpoints

The important design stance is simple:

> The kiosk should be a deterministic business system first, and an AI assistant second.

That is the difference between a demo that "works today" and a system that is still maintainable six months later.

---

## 2. Core Architecture Principle

The recommended local AI workflow for this kiosk is:

```text
Visitor detection
    -> greeting
    -> voice/text input
    -> STT
    -> text cleanup
    -> intent detection
    -> FAQ / database / retrieval
    -> LLM only when needed
    -> response text
    -> TTS / avatar speaking
    -> continue session or end session
```

In this repository, that principle is implemented through layered services, not through one giant prompt.

---

## 3. Simplified Workflow Mapped To Code

Workflow yang Anda kirim sudah sangat dekat dengan alur runtime di project ini. Berikut pemetaan langkah ringkasnya ke implementasi saat ini:

| Workflow step | Current implementation |
|---|---|
| `IDLE_STATE` | State machine berada di `KioskState.IDLE` di `app/state_machine.py` |
| Detect visitor via camera | `POST /vision/proximity-detect`, `POST /vision/proximity-detect-auto`, `POST /vision/detect-face` di `app/main.py`, diteruskan ke `detect_visitor_nearby()` dan `detect_face()` di `app/orchestrator.py` |
| Known face vs unknown face greeting | `detect_face()` memilih `_build_recognized_greeting()` atau `_build_guest_greeting()` di `app/orchestrator.py` |
| Wait input: voice or text | UI browser di `app/static/ui.html` mendukung voice dan text; backend menerima input lewat `POST /conversation/input` |
| `STT(audio)` | `WhisperSTTService.transcribe()` di `app/services/stt.py`; saat ini jalur default masih text pass-through, dan file-audio transcription tersedia lewat `transcribe_audio_file()` |
| `preprocess(text)` | `_preprocess_query()` di `app/orchestrator.py` |
| `detect_intent(clean_text)` | `IntentClassifierService.classify()` di `app/services/intent.py` |
| `get_session_context()` | `_get_session_context()` di `app/orchestrator.py`, backed by `ConversationMemoryManager` di `app/services/memory.py` |
| `FAQ` branch | `KnowledgeBaseService.lookup_faq_answer()` dipakai di jalur direct knowledge pada `process_conversation()` |
| `DATABASE` branch | Tidak ada satu fungsi `query_database()` tunggal; alur database-backed tersebar di `app/services/db.py`, `app/services/visit_flow.py`, dan `app/services/contact_action.py` |
| `RAG` branch | `KnowledgeRetrievalService.build_context()` di `app/services/retrieval.py`, lalu `OllamaLLMService.generate_intent()` menggunakan knowledge context |
| `CONTACT_EMPLOYEE` branch | `ContactActionService.handle_contact_employee()` di `app/services/contact_action.py` dan `WhatsAppService.notify_employee()` |
| default `LLM(clean_text)` | `OllamaLLMService.generate_intent()` di `app/services/llm.py` |
| `format_response(response)` | Di runtime saat ini peran ini diwakili oleh `_naturalize_response()` dan `_respond_and_speak()` di `app/orchestrator.py` |
| `TTS(final_text)` and speaking output | Backend memanggil `TTSService.speak()`; output user-facing aktif saat ini terutama browser speech synthesis + avatar `SPEAKING` di `app/static/ui.html` |
| Loop / end session | `process_conversation()` melanjutkan turn berikutnya; `end_session()` mengembalikan state ke `IDLE` |

Versi bisnis-singkatnya bisa dibaca seperti ini:

```text
IDLE
 -> detect visitor
 -> known / unknown greeting
 -> wait text or voice input
 -> STT if needed
 -> preprocess + intent + session context
 -> FAQ / database-backed action / RAG / contact employee / generic LLM
 -> format response
 -> TTS + speaking animation
 -> loop until session ends
```

Dua nuance penting dari implementasi saat ini:

- STT real untuk audio file sudah ada, tetapi jalur percakapan utama masih menerima teks sebagai input normal.
- TTS backend ada sebagai interface, namun output suara yang aktif untuk UI kiosk saat ini terutama memakai browser speech synthesis dan state avatar.

---

## 4. End-to-End Workflow

```mermaid
flowchart TD
    A[Idle kiosk] --> B{Visitor detected?}
    B -- No --> A
    B -- Yes --> C[Proximity detect / face scan]
    C --> D{Known face?}
    D -- Yes --> E[Personalized greeting]
    D -- No --> F[General greeting]
    E --> G[Visitor speaks or types]
    F --> G
    G --> H[STT or direct text]
    H --> I[Guardrail + preprocessing]
    I --> J[Intent classifier + session memory]
    J --> K{Employee visit request?}
    K -- Yes --> L[Guided visit flow]
    L --> M[Notify employee / queue retry]
    M --> N[Response text]
    K -- No --> O{Shortcut / fast path hit?}
    O -- Yes --> N
    O -- No --> P[Query routing]
    P --> Q{Direct company knowledge path?}
    Q -- Yes --> R[FAQ shortcut / profile shortcut / grounded retrieval]
    Q -- No --> S[Hybrid retrieval + optional LLM]
    R --> N
    S --> N
    N --> T[Store response + update context]
    T --> U[Browser TTS + avatar speaking]
    U --> V{Continue conversation?}
    V -- Yes --> G
    V -- No --> W[Session end -> idle]
```

---

## 5. Runtime State Machine

The kiosk is governed by an explicit state machine in `app/state_machine.py`.

```mermaid
stateDiagram-v2
    [*] --> BOOTING
    BOOTING --> IDLE

    IDLE --> PROXIMITY_DETECTED
    IDLE --> FACE_SCANNING
    IDLE --> FACE_DETECTED
    IDLE --> CONVERSING

    PROXIMITY_DETECTED --> FACE_SCANNING
    PROXIMITY_DETECTED --> SESSION_END
    PROXIMITY_DETECTED --> IDLE

    FACE_SCANNING --> GREETING
    FACE_SCANNING --> SESSION_END
    FACE_SCANNING --> IDLE

    GREETING --> CONVERSING
    GREETING --> SESSION_END

    FACE_DETECTED --> CONVERSING
    FACE_DETECTED --> SESSION_END

    CONVERSING --> PROCESSING_ACTION
    CONVERSING --> SESSION_END

    PROCESSING_ACTION --> CONVERSING
    PROCESSING_ACTION --> SESSION_END

    SESSION_END --> IDLE
```

This matters because the kiosk is not just answering text. It is controlling user presence, greeting, guided action, and safe reset behavior.

---

## 6. Runtime Pipeline In This Repository

### 6.1 Session Start and Visitor Detection

There are three main ways a session begins:

1. Camera-driven visitor detection through `/vision/proximity-detect`, `/vision/proximity-detect-auto`, or `/vision/detect-face`.
2. Manual session start through `POST /session/start`.
3. Admin or recovery flows that force the state machine back to `IDLE` through `POST /system/reset`.

Face handling is more than a stub. `app/services/face.py` already includes:

- camera loop management
- face sample preparation and registry storage
- LBPH recognition
- optional InsightFace embedding backend
- multi-frame confidence scoring
- camera presence and proximity estimation

### 6.2 Conversation Processing

Main route: `POST /conversation/input`

The current runtime path in `VirtualReceptionistOrchestrator.process_conversation()` is:

1. Validate session and state.
2. Run STT through `WhisperSTTService`.
3. Persist the user message to the database.
4. Preprocess text and advance session memory turn.
5. Run input guardrail checks.
6. Run deterministic/keyword intent classification through `IntentClassifierService`.
7. Record intent telemetry through `RuntimeObservabilityService`.
8. Try guided employee-visit flow first.
9. Try shortcut intents such as end-session, smalltalk redirection, or complaint handling.
10. Try deterministic employee-contact shortcut.
11. Try summarize-last shortcut.
12. Try fast-path router and cache layers:
    - L1 exact cache
    - L2 semantic cache
    - retrieval cache
13. Run `QueryRoutingService` to decide:
    - ask for clarification
    - reject out-of-scope question
    - use direct knowledge path
    - continue to retrieval/LLM path
14. If direct knowledge path is valid, answer through:
    - profile shortcut
    - FAQ shortcut
    - grounded answer from retrieval rows
    - floor/location fallback
15. If needed, build hybrid knowledge context from BM25 and vector search.
16. Optionally run live search for time-sensitive queries.
17. Call Ollama only when the earlier layers do not finish the job.
18. Run output guardrail checks.
19. Store assistant response, update session context, and trigger speech output.

### 6.3 Why This Is The Correct Shape

This runtime path is strong because it follows a good production rule:

- use fixed business logic for fixed business behavior
- use retrieval for company knowledge
- use LLM for reasoning, phrasing, or last-mile fallback

That keeps the system faster, cheaper, and easier to debug.

### 6.4 Employee Visit / Contact Workflow

The kiosk has a dedicated guided visit flow in `app/services/visit_flow.py`.

```mermaid
flowchart TD
    A[Visitor says they want to meet someone] --> B[Resolve employee name or department]
    B --> C[Confirm employee]
    C --> D[Ask whether visitor has appointment]
    D --> E[Collect visitor data]
    E --> F[Name]
    E --> G[Phone]
    E --> H[Company]
    E --> I[Purpose]
    F --> J[Create contact request]
    G --> J
    H --> J
    I --> J
    J --> K[Send WhatsApp notification]
    K --> L{Delivery status}
    L -- Sent --> M[Waiting response message]
    L -- Queued --> N[Retry queue]
    L -- Failed --> O[Manual receptionist fallback]
```

The contact action layer in `app/services/contact_action.py` also:

- logs contact attempts
- saves visit requests
- builds employee-facing WhatsApp message content
- queues retry jobs if delivery is not immediately successful

### 6.5 Knowledge Ingestion Pipeline

This is the separate knowledge pipeline that supports RAG-style behavior:

```mermaid
flowchart TD
    A[Admin uploads PDF / DOCX / TXT] --> B[extract_text]
    B --> C[chunk_text]
    C --> D[Store document metadata]
    D --> E[Store chunks]
    E --> F[Rebuild BM25 index]
    E --> G[Optional embedding generation]
    G --> H[Store vectors in PostgreSQL / pgvector]
    F --> I[Knowledge ready]
    H --> I
```

In this codebase:

- document parsing lives in `app/services/chunker.py`
- chunk and document persistence lives in `app/services/db.py`
- lexical search and FAQ shortcut logic live in `app/services/knowledge.py`
- vector retrieval lives in `app/services/retrieval.py` plus `app/services/embedding.py`

### 6.6 Admin and Operations Workflow

Admin workflow is not an afterthought. The repo already includes:

- login flow through `POST /admin/auth/login`
- bearer token verification through `GET /admin/auth/verify`
- dashboard overview
- runtime analytics
- visitor logs
- employee directory management
- face registry and retraining
- document management and preview
- service status panel
- WhatsApp retry controls
- operational control actions such as cache clear or knowledge reload

That is exactly the kind of operational layer a real kiosk system needs.

---

## 7. Service Architecture

| Layer | File | Role |
|---|---|---|
| API | `app/main.py` | Route entrypoint for kiosk, admin, vision, session, and knowledge endpoints |
| Auth | `app/auth.py` | Admin token signing and verification |
| Orchestrator | `app/orchestrator.py` | Central runtime coordinator |
| State machine | `app/state_machine.py` | Kiosk lifecycle control |
| Intent | `app/services/intent.py` | Fast intent classification before expensive steps |
| Query routing | `app/services/query_routing.py` | Clarification, follow-up resolution, direct-knowledge decision |
| Memory | `app/services/memory.py` | Session topic/entity memory and turn pruning |
| Fast path | `app/services/fast_path.py` | Shortcut routing and cache layers |
| Knowledge | `app/services/knowledge.py` | BM25 index, FAQ matching, scope analysis |
| Retrieval | `app/services/retrieval.py` | Hybrid BM25/vector retrieval with cache |
| Embedding | `app/services/embedding.py` | Embedding calls to Ollama |
| LLM | `app/services/llm.py` | Ollama response generation and deterministic fallbacks |
| STT | `app/services/stt.py` | Text pass-through today, audio transcription path ready |
| TTS | `app/services/tts.py` | Backend TTS interface, currently returning browser-first output path |
| Face | `app/services/face.py` | Detection, registry, training, recognition |
| Contact action | `app/services/contact_action.py` | Employee notification and wait-state response |
| Visit flow | `app/services/visit_flow.py` | Stateful guided visitor intake |
| WhatsApp | `app/services/wa.py` | Outbound notification client |
| Retry queue | `app/services/whatsapp_retry.py` | Deferred notification retry |
| Persistence | `app/services/db.py` | Sessions, messages, docs, chunks, embeddings, logs, employees |
| Cache | `app/services/cache.py` | Redis-backed cache abstraction |
| Observability | `app/services/observability.py` | Runtime metrics and event counters |
| Frontend | `app/static/ui.html` | Kiosk UI, browser speech synthesis, browser speech recognition |
| Admin UI | `app/static/admin.html`, `app/static/admin-login.html` | Monitoring and administration |

---

## 8. Core API Surface

### 8.1 Kiosk Runtime

- `GET /`
- `GET /ui`
- `POST /session/start`
- `POST /conversation/input`
- `POST /session/end`
- `GET /session/{session_id}`
- `GET /session/{session_id}/messages`

### 8.2 Vision and Presence

- `POST /vision/detect-face`
- `POST /vision/proximity-detect`
- `POST /vision/proximity-detect-auto`
- `POST /vision/camera-presence`

### 8.3 System Health and Control

- `GET /system/health`
- `GET /system/status`
- `POST /system/reset`

### 8.4 Admin Auth and Dashboard

- `GET /admin`
- `GET /admin/login`
- `POST /admin/auth/login`
- `GET /admin/auth/verify`
- `GET /admin/dashboard/overview`
- `GET /admin/analytics/runtime`
- `GET /admin/visitor-logs`
- `GET /admin/services/status`
- `POST /admin/control/{action}`

### 8.5 Admin Data Management

- documents: upload, list, preview, delete, import-local
- faces: register, list, rename, delete, retrain, model-status
- employees: list, create, update, delete
- visit requests and call logs
- admin settings and WhatsApp retry actions
- `POST /knowledge/search`

---

## 9. Current Status

### Implemented Well

- layered orchestration instead of a single LLM loop
- explicit kiosk state machine
- guided employee visit workflow
- hybrid retrieval architecture
- admin authentication
- visitor logs and dashboard endpoints
- face registry and recognition pipeline
- operational service status and analytics

### Partial or Worth Calling Out

- Browser speech synthesis is the active user-facing speech output path right now. Backend `TTSService` is still a stub interface.
- Main conversation handling mostly receives text input today. `WhisperSTTService` can do offline file transcription, but that full browser-to-audio-upload path is not the primary route yet.
- Live search exists, but should stay tightly scoped because this is fundamentally a local/company kiosk.

### Suggested Next Priorities

1. Finish the backend TTS path if server-generated audio is still a deployment requirement.
2. Wire full offline STT capture into the main kiosk experience if browser speech recognition should be removed.
3. Keep retrieval quality high before expanding LLM behavior.
4. Strengthen admin observability and deployment automation for kiosk mode.

---

## 10. Recommended Reading Order

1. `project_workflow_diagram.md` for the architecture snapshot.
2. `WORKFLOW.md` for the implementation walkthrough.
3. `app/orchestrator.py` for the exact runtime decision tree.
