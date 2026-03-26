# Virtual Receptionist (Local-First FastAPI)

## Dokumentasi

- Diagram workflow ringkas: [project_workflow_diagram.md](project_workflow_diagram.md)
- Workflow implementasi saat ini: [WORKFLOW.md](WORKFLOW.md)
- Rekomendasi arsitektur pipeline (Ollama + pgvector): [ARSITEKTUR_ALUR_SISTEM_OLLAMA.md](ARSITEKTUR_ALUR_SISTEM_OLLAMA.md)
- Panduan aktivasi pgvector murni (Windows + Laragon): [PANDUAN_PGVECTOR_WINDOWS_LARAGON.md](PANDUAN_PGVECTOR_WINDOWS_LARAGON.md)
- Setup Docker project + pgvector via container: [DOCKER_SETUP.md](DOCKER_SETUP.md)

Backend skeleton ini mengikuti flow 6-layer:

1. Initialization & hardware check  
2. Face recognition  
3. Speech loop (STT -> LLM -> TTS)  
4. Intent handling  
5. WhatsApp trigger  
6. Logging & session closing  

State machine yang dipakai:

- `BOOTING`
- `IDLE`
- `PROXIMITY_DETECTED`
- `FACE_SCANNING`
- `GREETING`
- `CONVERSING`
- `PROCESSING_ACTION`
- `SESSION_END`

## Run

```bash
pip install .
uvicorn app.main:app --reload
```

Jika ingin backend embedding ArcFace (InsightFace), install extra dependency:

```bash
pip install ".[face-embeddings]"
```

Jika ingin mode editable (`pip install -e .`), pastikan `pip` versi baru.

Opsional: salin `.env.example` menjadi `.env` lalu sesuaikan konfigurasi.
Semua environment variable menggunakan prefix `VR_` untuk menghindari bentrok dengan env global sistem.

## Run dengan Docker

Untuk menjalankan stack penuh (FastAPI + PostgreSQL/pgvector + Ollama):

```bash
docker compose up --build
```

Dokumentasi detail: [DOCKER_SETUP.md](DOCKER_SETUP.md)

### Cara menjalankan project (disarankan)

1. Pastikan Docker Desktop status **Running**.
2. Dari root project, jalankan:

```bash
docker compose up --build -d
```

3. Pull model Ollama di dalam container (sekali saja):

```bash
docker compose exec ollama ollama pull llama3.2:3b
docker compose exec ollama ollama pull nomic-embed-text
```

4. Cek service:

```bash
docker compose ps
```

5. Cek health API:

```bash
curl http://127.0.0.1:8000/system/health
```

6. Buka aplikasi:

- UI utama: `http://127.0.0.1:8000`
- API docs: `http://127.0.0.1:8000/docs`

7. Stop service:

```bash
docker compose down
```

Catatan: konfigurasi Docker saat ini menggunakan database `virtual_receptionist2` (lihat `.env.docker` dan `docker-compose.yml`).

### Cara menjalankan tanpa Docker (opsional)

```bash
pip install .
uvicorn app.main:app --reload
```

## API utama

- `GET /` -> halaman UI utama (index kiosk)
- `GET /admin` -> halaman panel admin terpisah
- `POST /system/start` -> boot + health check
- `GET /system/health` -> status semua service
- `GET /system/status` -> state machine status
- `POST /vision/detect-face` -> mulai sesi dari face detection
- `POST /vision/proximity-detect` -> auto trigger sesi + greeting saat visitor masuk jarak interaksi
- `POST /vision/proximity-detect-auto` -> mode alat seadanya: webcam + ukuran wajah terbesar (tanpa sensor jarak khusus)
- `POST /session/start` -> mulai sesi manual (fallback saat kamera bermasalah)
- `POST /conversation/input` -> loop percakapan (STT -> LLM -> intent -> action/TTS)
- `POST /session/end` -> akhiri sesi
- `GET /session/{session_id}` -> ringkasan sesi
- `GET /session/{session_id}/messages` -> log percakapan
- `POST /admin/faces` -> registrasi wajah user terdaftar (upload 1-30 foto)
- `GET /admin/faces` -> daftar user wajah terdaftar
- `DELETE /admin/faces/{profile_id}` -> hapus profil wajah + sample
- `GET /admin/employees` -> daftar karyawan (opsional `active_only=true`)
- `POST /admin/employees` -> tambah karyawan
- `PUT /admin/employees/{employee_id}` -> ubah data karyawan
- `DELETE /admin/employees/{employee_id}` -> hapus data karyawan
- `GET /admin/visit-requests` -> ringkasan kunjungan terstruktur (hasil flow bertemu karyawan)
- `POST /admin/documents` -> upload dokumen knowledge (otomatis di-chunk & diindex)
- `GET /admin/documents` -> daftar dokumen knowledge
- `DELETE /admin/documents/{doc_id}` -> hapus dokumen knowledge + chunk terkait

### Route legacy / testing

- `GET /ui` dipertahankan sebagai route legacy dan akan redirect ke `/`.
- `POST /system/start` ditandai deprecated: tetap tersedia untuk kebutuhan test/dev,
  tetapi produksi cukup mengandalkan startup otomatis + endpoint health/status.

## Catatan implementasi

- Backend database mendukung:
  - `VR_DATABASE_BACKEND=postgresql` (default, pakai `asyncpg`)
  - `VR_DATABASE_BACKEND=inmemory` (fallback lokal cepat)
- Setup koneksi database dipusatkan di `.env` via `VR_DATABASE_*` atau `VR_DATABASE_URL`.
- Saat backend PostgreSQL aktif dan `VR_DATABASE_AUTO_INIT_SCHEMA=true`, tabel `sessions`, `messages`, `call_logs` dibuat otomatis saat boot.
- Phase 1 hardening:
  - Deterministic intent guard untuk `end_session` dan `request_contact_employee`.
  - Grounding jawaban dari knowledge base + chunk dokumen internal.
  - Pertanyaan info perusahaan tanpa konteks resmi akan dijawab sebagai `informasi belum tersedia`.
- Flow bertemu karyawan sekarang bersifat terpandu (multi-step):
  - Minta nama/departemen jika belum jelas.
  - Konfirmasi karyawan tujuan.
  - Tanya status janji (sudah/belum).
  - Kumpulkan data tamu (nama, telepon, perusahaan opsional, keperluan).
  - Kirim notifikasi WhatsApp terformat profesional ke karyawan.
  - Tawarkan bantuan lanjutan, lalu tutup sesi saat pengunjung menjawab tidak.
- Konfigurasi knowledge base:
  - `VR_KNOWLEDGE_ENABLED=true`
  - `VR_KNOWLEDGE_RETRIEVAL_MODE=hybrid` (BM25 cepat terlebih dulu, vector sebagai fallback)
  - `VR_KNOWLEDGE_BM25_MIN_SCORE=2.0`
  - `VR_KNOWLEDGE_INTENT_CONFIDENCE_THRESHOLD=0.6`
  - `VR_KNOWLEDGE_CONTEXT_CONFIDENCE_THRESHOLD=0.45`
  - `VR_KNOWLEDGE_CONTEXT_MAX_CHUNKS=3` (batasi context yang dikirim agar stabil dan cepat)
- Konfigurasi LLM (Ollama):
  - `VR_OLLAMA_MODEL=llama3.2:3b`
  - `VR_LLM_TEMPERATURE=0.2`
  - `VR_LLM_MAX_TOKENS=120`
  - `VR_LLM_NUM_CTX=2048`
  - `VR_LLM_ANSWER_MODE=auto` (disarankan untuk respons lebih cepat & fallback aman)
  - `VR_CONVERSATION_LLM_HARD_TIMEOUT_SECONDS=12` (batas keras agar UI tidak menunggu terlalu lama)
  - `VR_CONVERSATION_CONTEXT_MEMORY_TURNS=5` (memory follow-up expire otomatis setelah 3-5 turn)
  - `VR_LIVE_SEARCH_ENABLED=false` (default untuk menjaga jawaban tetap grounded ke knowledge internal)
- Konfigurasi TTS (Coqui XTTS v2):
  - `VR_TTS_PRIMARY_ENGINE=coqui_xtts`
  - `VR_TTS_XTTS_MODEL_NAME=tts_models/multilingual/multi-dataset/xtts_v2`
  - `VR_TTS_XTTS_DEFAULT_LANGUAGE=id`
  - `VR_TTS_XTTS_DEFAULT_SPEAKER_WAV=` (opsional, untuk voice cloning)
  - `VR_TTS_XTTS_PRELOAD=true`
  - `VR_TTS_COQUI_TOS_AGREED=true` (setelah menyetujui CPML)
  - Catatan: XTTS v2 belum menyediakan kode bahasa `id`; sistem akan fallback otomatis ke `en` untuk teks Indonesia.
- Jika Ollama down/timeout, sistem fallback ke intent heuristik.
- Jika WA service down, sistem beri instruksi manual dan tetap log call.
- Timeout sesi diatur lewat `VR_SESSION_TIMEOUT_SECONDS` (default 60 detik).
- Face recognition mendukung mode backend:
  - `VR_FACE_BACKEND=auto` (default): coba InsightFace ArcFace dulu, fallback ke LBPH.
  - `VR_FACE_BACKEND=insightface`: paksa embedding ArcFace.
  - `VR_FACE_BACKEND=lbph`: paksa LBPH.
- Untuk ArcFace, install `insightface` + `onnxruntime` (via extra `face-embeddings`).
- Untuk LBPH, tetap membutuhkan `opencv-contrib-python` (modul `cv2.face`).
- Konfigurasi trigger/scanning:
  - `VR_PROXIMITY_THRESHOLD_M=1.0`
  - `VR_PROXIMITY_BOX_RATIO_THRESHOLD=0.08`
  - `VR_FACE_SCAN_FRAMES=5`
  - `VR_FACE_MATCH_THRESHOLD=0.62`
  - `VR_FACE_UNCERTAIN_THRESHOLD=0.52`
  - `VR_FACE_GREETING_COOLDOWN_SECONDS=10`
  - `VR_FACE_REGISTRY_DIR=data/face_registry`
  - `VR_FACE_PRESENCE_POLL_MS=300`
  - `VR_FACE_MISSING_STREAK_THRESHOLD=2`
  - `VR_FACE_BACKEND=auto`
  - `VR_FACE_LBPH_DISTANCE_MAX=120`
  - `VR_FACE_MIN_PROFILE_SAMPLES=5`
  - `VR_FACE_QUALITY_MIN_BOX_RATIO=0.015`
  - `VR_FACE_QUALITY_MIN_BRIGHTNESS=35`
  - `VR_FACE_QUALITY_MAX_BRIGHTNESS=220`
  - `VR_FACE_QUALITY_BLUR_THRESHOLD=30`
- Untuk simulasi confidence di local test endpoint, `known_face_id` bisa pakai format `emp_andi@0.52`.

## Roadmap integrasi real

1. Ganti `WhisperSTTService.transcribe` agar menerima stream audio/file.
2. Fine-tune profil suara XTTS untuk identitas brand (voice cloning terkurasi).
3. Sambungkan `FaceRecognitionService` ke kamera + embedding vector search (`pgvector`).
4. Sambungkan `WhatsAppService` ke microservice WA produksi.

## Troubleshooting Cepat

- Jika health check database menampilkan `password authentication failed for user "postgres"`:
  1. Jalankan PowerShell **as Administrator**.
  2. Eksekusi:  
     `powershell -ExecutionPolicy Bypass -File .\scripts\reset-postgres-password.ps1 -NewPassword 'postgres'`
  3. Pastikan `.env` berisi password yang sama pada `VR_DATABASE_PASSWORD`.
  4. Restart API, lalu cek ulang `GET /system/health`.

- Jika WhatsApp service down:
  - Tetap aman untuk MVP karena default `VR_WHATSAPP_REQUIRED=false`.
