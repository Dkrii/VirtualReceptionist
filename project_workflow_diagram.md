# Virtual Receptionist Kiosk - Production Workflow Diagram

**Project:** Virtual Receptionist Kiosk PT Akebono Brake Astra Indonesia  
**Last Updated:** 2026-03-26  
**Positioning:** deterministic kiosk system first, AI enhancement second

---

## 1. Design Rule

- Do not design the kiosk as `user -> LLM -> answer`.
- Put deterministic routing, session control, retrieval, and contact actions before generative AI.
- Use LLM only when shortcut logic, FAQ, grounded retrieval, or fixed business flow is not enough.
- Keep knowledge ingestion separate from runtime conversation flow.
- Treat voice, face, visit request, and admin operations as parts of one orchestrated system.

---

## 2. Simplified Core Workflow

Diagram berikut mengikuti alur bisnis inti yang Anda kirim: mulai dari `IDLE_STATE`, deteksi visitor, pemrosesan input, keputusan respons, lalu loop kembali sampai sesi selesai.

```mermaid
flowchart TD
    A[START] --> B[IDLE_STATE]
    B --> C[Detect Visitor via Camera]
    C --> D{Known face?}
    D -- Yes --> E[Greeting: Selamat datang kembali, name]
    D -- No --> F[Greeting: Selamat datang]
    E --> G[Wait Input]
    F --> G
    G --> H{Voice input?}
    H -- Yes --> I[STT audio to text]
    H -- No --> J[Use input_text]
    I --> K[Process Text: preprocess + detect_intent + get_session_context]
    J --> K
    K --> L{Decision Engine}
    L -- FAQ --> M[search_faq]
    L -- DATABASE --> N[query_database]
    L -- RAG --> O[vector_search then LLM with docs]
    L -- CONTACT_EMPLOYEE --> P[notify_employee]
    L -- Other --> Q[LLM on clean text]
    M --> R[Response Builder: format_response]
    N --> R
    O --> R
    P --> R
    Q --> R
    R --> S[Output: TTS + play_audio + speaking animation]
    S --> T{session_active?}
    T -- Yes --> G
    T -- No --> B
```

Catatan implementasi: di repository ini, cabang `FAQ`, `DATABASE`, dan `RAG` tidak berdiri sebagai satu fungsi tunggal per nama, tetapi diwujudkan lewat service yang berbeda di layer routing, retrieval, database, dan contact action.

---

## 3. High-Level Visitor Flow

```mermaid
flowchart TD
    A[Idle screen / avatar idle] --> B{Visitor detected?}
    B -- No --> A
    B -- Yes --> C[Proximity check / face scan]
    C --> D{Known face?}
    D -- Yes --> E[Personalized greeting]
    D -- No --> F[General greeting]
    E --> G[Visitor speaks or types]
    F --> G
    G --> H[STT or direct text input]
    H --> I[Text cleanup + guardrail]
    I --> J[Intent classification + session context]
    J --> K{Employee visit flow?}
    K -- Yes --> L[Collect visitor data + confirm target employee]
    L --> M[Contact employee / WhatsApp queue]
    M --> N[Response text]
    K -- No --> O{Fast path / shortcut hit?}
    O -- Yes --> N
    O -- No --> P{Direct knowledge answer?}
    P -- Yes --> Q[FAQ shortcut / profile shortcut / grounded answer]
    Q --> N
    P -- No --> R[Hybrid retrieval BM25 + vector]
    R --> S{Relevant context found?}
    S -- Yes --> T[Grounded answer or LLM with context]
    S -- No --> U[Fallback response or LLM only]
    T --> N
    U --> N
    N --> V[Browser TTS + speaking animation]
    V --> W{Need follow-up?}
    W -- Yes --> G
    W -- No --> X[Session end -> back to idle]
```

---

## 4. Conversation Decision Engine

```mermaid
flowchart LR
    A[Visitor input] --> B[STT / text pass-through]
    B --> C[Guardrail]
    C --> D[Intent classifier]
    D --> E{Guided visit flow?}
    E -- Yes --> F[Collect identity, phone, purpose, appointment]
    F --> G[Contact action]
    G --> Z[Assistant response]
    E -- No --> H{Shortcut intent?}
    H -- Yes --> Z
    H -- No --> I{Fast path cache hit?}
    I -- Yes --> Z
    I -- No --> J[Query routing]
    J --> K{Direct knowledge path?}
    K -- Yes --> L[FAQ / profile / grounded retrieval]
    L --> Z
    K -- No --> M[Hybrid retrieval]
    M --> N{Company info query?}
    N -- Yes --> O[LLM with knowledge context]
    N -- No --> P[LLM with history only]
    O --> Z
    P --> Z
    Z --> Q[Store message + update memory]
    Q --> R[Browser speech synthesis]
```

---

## 5. Five-Layer Architecture

```mermaid
flowchart TD
    subgraph INPUT[Input Layer]
        CAM[Camera]
        MIC[Microphone]
        TOUCH[Touchscreen / keyboard]
    end

    subgraph ORCH[Orchestration Layer]
        API[FastAPI routes]
        SM[State machine]
        ORCH_CORE[VirtualReceptionistOrchestrator]
        AUTH[Admin auth]
    end

    subgraph DECISION[Decision Layer]
        GRD[Guardrail]
        INTENT[Intent classifier]
        MEM[Session memory]
        ROUTER[Query routing]
        FAST[Fast path L1/L2 cache]
        VISIT[Employee visit flow]
    end

    subgraph KNOWLEDGE[Knowledge Layer]
        FAQ[FAQ shortcut inside knowledge service]
        BM25[BM25 chunk search]
        VEC[Vector retrieval]
        DOCS[Document chunks]
        PG[(PostgreSQL / pgvector)]
        REDIS[(Redis cache optional)]
    end

    subgraph AIACTION[AI and Action Layer]
        LLM[Ollama LLM]
        EMB[Embedding service]
        LIVE[Live search optional]
        CONTACT[WhatsApp contact action]
        OBS[Observability]
    end

    subgraph OUTPUT[Output Layer]
        UI[UI response]
        TTS[Browser TTS]
        AVATAR[Avatar speaking state]
        ADMIN[Admin dashboard]
    end

    CAM --> API
    MIC --> API
    TOUCH --> API
    API --> AUTH
    API --> SM
    API --> ORCH_CORE
    ORCH_CORE --> GRD
    ORCH_CORE --> INTENT
    ORCH_CORE --> MEM
    ORCH_CORE --> ROUTER
    ORCH_CORE --> FAST
    ORCH_CORE --> VISIT
    ROUTER --> FAQ
    ROUTER --> BM25
    ROUTER --> VEC
    BM25 --> DOCS
    VEC --> PG
    DOCS --> PG
    BM25 --> REDIS
    VEC --> REDIS
    ORCH_CORE --> LLM
    ORCH_CORE --> EMB
    ORCH_CORE --> LIVE
    ORCH_CORE --> CONTACT
    ORCH_CORE --> OBS
    ORCH_CORE --> UI
    UI --> TTS
    TTS --> AVATAR
    ORCH_CORE --> ADMIN
```

---

## 6. Repository Mapping

| Layer | File | Responsibility |
|---|---|---|
| Entry/API | `app/main.py` | FastAPI routes for kiosk, admin, health, face, session, and knowledge |
| Auth | `app/auth.py` | Admin token generation and verification |
| Orchestration | `app/orchestrator.py` | Main coordinator for state, routing, retrieval, LLM, visit flow, and response generation |
| State Control | `app/state_machine.py` | Allowed kiosk transitions from `BOOTING` to `SESSION_END` |
| Intent | `app/services/intent.py` | Deterministic and keyword-based intent classification |
| Query Routing | `app/services/query_routing.py` | Clarification, follow-up resolution, in-scope check, direct-knowledge decision |
| Knowledge | `app/services/knowledge.py` | BM25 index, FAQ lookup, scope detection, grounded context building |
| Retrieval | `app/services/retrieval.py` | Hybrid BM25/vector retrieval, cache, follow-up query rewrite |
| Embedding | `app/services/embedding.py` | Ollama embedding calls for semantic retrieval |
| Memory | `app/services/memory.py` | Session context, last topic, entity memory, turn pruning |
| Fast Path | `app/services/fast_path.py` | Router shortcut, L1 exact cache, L2 semantic cache, retrieval cache |
| Voice Input | `app/services/stt.py` | Text pass-through now, audio transcription path ready when enabled |
| Face | `app/services/face.py` | Camera loop, face registry, model training, multi-frame matching |
| Visit Flow | `app/services/visit_flow.py` | Guided employee-visit conversation and visitor data collection |
| Contact Action | `app/services/contact_action.py` | WhatsApp message building, visit request persistence, wait response |
| WhatsApp | `app/services/wa.py` | Outbound employee notification client |
| WhatsApp Retry | `app/services/whatsapp_retry.py` | Deferred retry queue for failed notifications |
| Persistence | `app/services/db.py` | Sessions, messages, documents, chunks, embeddings, employees, logs |
| Cache | `app/services/cache.py` | Redis cache abstraction for retrieval and app data |
| Observability | `app/services/observability.py` | Runtime analytics for intent, retrieval, and action events |
| Frontend | `app/static/ui.html` | Kiosk UI, browser speech synthesis, browser speech recognition |
| Admin UI | `app/static/admin.html`, `app/static/admin-login.html` | Dashboard, visitor logs, document/face/employee management |

---

## 7. Knowledge Ingestion Pipeline

```mermaid
flowchart TD
    A[Admin uploads document] --> B[extract_text]
    B --> C[chunk_text]
    C --> D[Store document metadata]
    D --> E[Store chunks in PostgreSQL]
    E --> F[Index BM25 in memory]
    E --> G[Optional embedding backfill]
    G --> H[Store vectors in PostgreSQL / pgvector]
    F --> I[Knowledge ready for runtime search]
    H --> I
```

---

## 8. Current Implementation Notes

- Main conversation route is `POST /conversation/input`, not the older `/conversation/reply`.
- The system already behaves like a layered assistant, not a plain chatbot.
- FAQ is not a separate microservice. It is a shortcut path inside `KnowledgeBaseService`.
- Retrieval is hybrid-capable: BM25 first, vector search when embeddings are enabled, with cache in front.
- Browser speech synthesis is the active response audio path today. `TTSService` is present as backend interface/stub.
- `WhisperSTTService` currently accepts text directly in the normal path and can transcribe audio files when real STT is enabled.
- Face recognition is real-ready: camera presence checks, face registry, training, and multi-frame confidence scoring already exist.
- Guided employee visit flow is stateful and production-oriented: confirm employee, ask appointment, collect visitor identity, then notify employee and queue retries if needed.

---

## 9. Recommended Reading Order

1. Read this file for the big picture.
2. Read `WORKFLOW.md` for the implementation walkthrough.
3. Read `app/orchestrator.py` if you want the exact runtime decision logic.
