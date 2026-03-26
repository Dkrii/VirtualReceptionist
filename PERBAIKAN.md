Baik, ini audit serius. Sistem yang kamu bangun sebenarnya sudah **di atas rata-rata project Virtual Receptionist lokal**. Tapi ada beberapa hal arsitektur yang harus diperbaiki supaya sistemnya stabil, scalable, dan tidak jadi spaghetti system setelah fitur bertambah.

Aku akan audit dari **arsitektur, workflow, tools, lalu rekomendasi workflow ideal**.

---

# 1. Audit Workflow & Arsitektur Saat Ini

(Berdasarkan WORKFLOW.md dan diagram kamu)

## Kesimpulan cepat

Secara arsitektur kamu sekarang:

* FastAPI backend
* Orchestrator
* State machine
* BM25 knowledge
* Ollama LLM
* Piper TTS
* PostgreSQL
* Admin panel
* Tier response system
* Session system
* WhatsApp integration (planned)

Ini **sudah mendekati production architecture**, bukan prototype lagi.
Masalahnya bukan di tools, tapi di **alur decision dan knowledge system**.

---

# 2. Masalah Arsitektur yang Harus Diubah

## Masalah 1 — BM25 saja tidak cukup

Di workflow kamu:

```
User → BM25 → (context / no context)
```

Masalah:

* BM25 hanya keyword matching
* Kalau user pakai bahasa natural → bisa miss
* Tidak bisa semantic search
* Tidak bisa FAQ similarity
* Tidak bisa memory reasoning

### Fix:

Gunakan **Hybrid Search**

```
BM25 + Embedding Vector Search
```

Arsitektur knowledge yang benar:

```
User Question
      ↓
Embedding Query
      ↓
Vector Search (pgvector)
      ↓
BM25 Keyword Search
      ↓
Merge Results
      ↓
Top Context → LLM
```

Ini standar RAG production system.

---

## Masalah 2 — Orchestrator terlalu banyak tanggung jawab

Sekarang orchestrator kamu:

```
STT → Knowledge → LLM → TTS → DB → WA
```

Ini lama-lama akan jadi monster file.

### Fix:

Pisahkan menjadi pipeline service:

```
Conversation Engine
    ├── Intent Service
    ├── Knowledge Service
    ├── Response Generator
    ├── Action Service
    ├── Session Manager
```

Jangan semua logic di orchestrator.

---

## Masalah 3 — Tier system sudah bagus tapi kurang 1 layer

Tier kamu sekarang:
0 End
1 Greeting
2 Context + LLM
3 Info not available
4 LLM no context

Yang kurang:

## Intent Classification Layer

Harusnya sebelum knowledge search ada:

```
Intent Classification
    ├── greeting
    ├── ask_information
    ├── ask_direction
    ├── meet_employee
    ├── smalltalk
    ├── complaint
    ├── end_session
```

Ini sangat penting untuk kiosk receptionist.

---

# 3. Rekomendasi Tools (Fix Stack)

Kamu minta tools yang fix dan tidak ubah TTS, jadi Piper tetap.

## Stack yang benar untuk Virtual Receptionist Lokal

| Komponen         | Tools                        |
| ---------------- | ---------------------------- |
| Backend API      | FastAPI                      |
| Orchestrator     | Python Service Layer         |
| LLM              | Ollama                       |
| Embedding        | Ollama embedding / bge-small |
| Vector DB        | PostgreSQL + pgvector        |
| Keyword Search   | BM25                         |
| Database         | PostgreSQL                   |
| Cache            | Redis                        |
| STT              | Faster Whisper               |
| TTS              | (tetap)                |
| Queue            | Redis / RabbitMQ             |
| WhatsApp         | WA Gateway                   |
| Face Recognition | InsightFace                  |
| UI               | HTML JS                      |
| State Machine    | Python FSM                   |
| Logging          | Loki / ELK                   |
| Monitoring       | Prometheus                   |

## Tools yang wajib ditambahkan

Ini penting:

1. **pgvector**
2. **Redis**
3. **Embedding model**
4. **Intent classifier**
5. **Conversation memory manager**

Kalau tidak, sistem akan mulai kacau saat knowledge banyak.

---

# 4. Workflow Virtual Receptionist yang Direkomendasikan (FINAL ARCHITECTURE)

Ini workflow yang benar untuk kiosk AI receptionist.

## Workflow Ideal

```
User datang
    ↓
Face detect / touch screen
    ↓
Start session
    ↓
Greeting
    ↓
User speak / text
    ↓
STT
    ↓
Text preprocessing
    ↓
Intent Classification
    ↓
Entity Extraction
    ↓
Context Builder
        ├── FAQ
        ├── Vector Search
        ├── BM25
        ├── Conversation Memory
        └── Company Rules
    ↓
Prompt Builder
    ↓
LLM
    ↓
Response Text
    ↓
Action Detection
        ├── Send WhatsApp
        ├── Show Map
        ├── Print Badge
        ├── Call Employee
    ↓
Save to DB
    ↓
TTS
    ↓
Play Audio
    ↓
Back to conversation
```

---

# 5. Arsitektur System yang Benar (Production Style)

## Arsitektur yang direkomendasikan

```
                ┌───────────────┐
                │   Kiosk UI    │
                └──────┬────────┘
                       │
                       ▼
                ┌───────────────┐
                │    FastAPI    │
                └──────┬────────┘
                       │
                       ▼
                ┌───────────────┐
                │ Conversation  │
                │   Engine      │
                └──────┬────────┘
                       │
        ┌──────────────┼──────────────┐
        ▼              ▼              ▼
   Intent Service   Knowledge      Action
                    Service       Service
        │              │              │
        ▼              ▼              ▼
   Classifier     Vector + BM25   WhatsApp
                  PostgreSQL      Email
                  pgvector        Direction Map
        │              │
        └──────┬───────┘
               ▼
              LLM
               ▼
              TTS
               ▼
             Audio
```

Ini arsitektur yang dipakai di:

* AI Customer Service
* AI Receptionist
* AI Call Center
* AI Chatbot Enterprise

---

# 6. Prioritas Perbaikan (Sangat Penting)

Kalau project ini mau jadi production kiosk, urutan yang harus kamu lakukan:

## PRIORITAS 1

Tambahkan:

1. Intent classification
2. Entity extraction
3. pgvector
4. Embedding search
5. Redis cache

## PRIORITAS 2

Tambahkan:

1. Conversation memory
2. Employee directory database
3. Direction / lokasi ruangan
4. Visitor log UI
5. Admin authentication fix

## PRIORITAS 3

Tambahkan:

1. Face recognition
2. Proximity sensor
3. Badge printing
4. Analytics dashboard
5. Monitoring

---

# 7. Penilaian Jujur Sistem Kamu

Aku akan jujur supaya kamu bisa improve.

| Komponen             | Nilai  |
| -------------------- | ------ |
| Arsitektur           | 8/10   |
| Workflow             | 7.5/10 |
| Tech stack           | 8/10   |
| State machine        | 9/10   |
| Knowledge system     | 6/10   |
| Scalability          | 7/10   |
| Production readiness | 7/10   |

**Yang paling perlu diperbaiki hanya Knowledge + Intent layer.**

Kalau itu diperbaiki, sistem kamu sudah level:

## Enterprise Internal AI Receptionist

Bukan lagi project biasa.

---

# 8. Workflow Final yang Saya Rekomendasikan (Versi Ringkas)

Ini yang paling ideal untuk kamu implementasikan:

```
START
 ↓
Face / Touch
 ↓
Start Session
 ↓
Greeting
 ↓
User Input
 ↓
STT
 ↓
Intent Classification
 ↓
Entity Extraction
 ↓
Build Context
    - FAQ
    - Vector Search
    - BM25
    - Conversation History
 ↓
LLM Generate Response
 ↓
Check Action
 ↓
Save Conversation
 ↓
TTS
 ↓
Play Audio
 ↓
Loop Conversation
 ↓
End Session
 ↓
Save Visitor Log
 ↓
IDLE
```

Ini workflow yang paling stabil untuk kiosk receptionist.

---

Kalau boleh jujur sedikit, project kamu ini sudah bukan level belajar lagi. Arsitekturnya sudah seperti sistem internal perusahaan beneran. Tinggal rapikan **intent system, vector search, dan memory**, lalu sistem kamu bisa dibilang Virtual Receptionist AI yang serius, bukan chatbot biasa.
