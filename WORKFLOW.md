# Virtual Receptionist — Workflow & Tech Stack Documentation

**Proyek:** Virtual Receptionist Kiosk PT Akebono Brake Astra Indonesia  
**Tanggal:** Maret 2026  
**Status Build:** Development / Internal Testing

---

## DAFTAR ISI

1. [Gambaran Umum Sistem](#1-gambaran-umum-sistem)
2. [Arsitektur Sistem](#2-arsitektur-sistem)
3. [Alur Kerja Lengkap (Workflow)](#3-alur-kerja-lengkap-workflow)
4. [Tech Stack Lengkap](#4-tech-stack-lengkap)
5. [Status Progress Fitur](#5-status-progress-fitur)
6. [Struktur Folder Project](#6-struktur-folder-project)
7. [Konfigurasi (.env)](#7-konfigurasi-env)
8. [Arsitektur Rekomendasi](#8-arsitektur-rekomendasi)

---

## 1. GAMBARAN UMUM SISTEM

Virtual Receptionist adalah sistem kiosk berbasis AI yang berjalan **100% lokal** (tidak memerlukan koneksi internet untuk fungsi inti). Tamu yang datang ke lobby PT Akebono Brake Astra Indonesia dapat berinteraksi dengan sistem untuk:

- Mendapatkan informasi tentang perusahaan
- Menghubungi karyawan tertentu via WhatsApp
- Mengajukan pertanyaan dalam Bahasa Indonesia
- Mendapatkan jawaban bersuara (Text-to-Speech)

Seluruh pemrosesan AI (LLM, TTS) berjalan di mesin lokal — **data tidak pernah dikirim ke cloud** (kecuali Live Search DuckDuckGo jika diaktifkan).

---

## 2. ARSITEKTUR SISTEM

```
┌─────────────────────────────────────────────────────────────┐
│                    BROWSER / KIOSK UI                        │
│              app/static/ui.html                              │
│  - Tampilan layar sentuh                                     │
│  - Browser Web Speech API (STT fallback)                     │
│  - Audio playback <audio> tag                                │
│  - Admin Panel (Dokumen + Face Registry)                     │
└───────────────────────┬─────────────────────────────────────┘
                        │ HTTP REST (JSON)
                        ▼
┌─────────────────────────────────────────────────────────────┐
│               FASTAPI BACKEND (Port 8000)                    │
│                    app/main.py                               │
│  Endpoints:                                                  │
│  POST /session/start          → mulai sesi tamu             │
│  POST /conversation/reply     → kirim pertanyaan            │
│  POST /session/end            → akhiri sesi                 │
│  GET  /audio/{filename}       → ambil file WAV TTS          │
│  POST /admin/documents        → upload dokumen              │
│  GET  /admin/documents        → list dokumen                │
│  DELETE /admin/documents/{id} → hapus dokumen              │
│  POST /knowledge/search       → cari konten BM25            │
│  (FAQ endpoints removed)                                     │
└───────────────────────┬─────────────────────────────────────┘
                        │
                        ▼
┌─────────────────────────────────────────────────────────────┐
│              ORCHESTRATOR (Otak Sistem)                      │
│              app/orchestrator.py                             │
│  Mengkoordinasikan semua service:                            │
│  STT → Knowledge → LLM → TTS → DB → WhatsApp               │
└──────┬──────┬──────┬──────┬──────┬───────────┬─────────────┘
       │      │      │      │      │            │
       ▼      ▼      ▼      ▼      ▼            ▼
     STT  Knowledge  LLM   TTS    DB         WhatsApp
   Whisper BM25+Chunk Ollama Piper Postgres  Service
```

---

## 3. ALUR KERJA LENGKAP (WORKFLOW)

### 3.1 State Machine (Mesin Status)

Sistem menggunakan finite state machine yang ketat. Setiap aksi hanya bisa dilakukan dari state yang tepat.

```
BOOTING
   │ (boot selesai, semua service OK)
   ▼
IDLE ──────────────────────────────────────┐
   │ (tamu terdeteksi kamera / klik layar) │
   ▼                                       │
FACE_DETECTED                              │
   │ (sesi dibuat, salam diucapkan)        │
   ▼                                       │
CONVERSING ◄──────────────────────┐        │
   │ (tamu kirim pesan)            │        │
   ▼                               │        │
PROCESSING_ACTION                  │        │
   │ (misal: hubungi karyawan)     │        │
   └───────────────────────────────┘        │
   │ (tamu selesai / sesi timeout)          │
   ▼                                        │
SESSION_END                                 │
   └────────────────────────────────────────┘
```

### 3.2 Alur Percakapan (Conversation Pipeline)

Ini adalah inti sistem — setiap kali tamu mengirim pesan, sistem menjalankan pipeline ini:

```
Tamu kirim teks / suara
         |
         v
1) STT (Whisper / teks langsung)
         |
         v
2) Knowledge Context (BM25 dokumen)
   - match -> siapkan konteks
   - tidak ada -> konteks kosong
         |
         v
3) Ollama (gunakan konteks + history)
```

**Detail Tier Decision (4 tingkat respons):**

| Tier | Kondisi | Tindakan | Kecepatan |
|------|---------|----------|-----------|
| **0** | Kata kunci selesai/bye | End session deterministik | < 1ms |
| **1** | Salam (halo, pagi, dll) | Balas salam tanpa LLM | < 1ms |
| **2** | Konteks dokumen tersedia | Panggil Ollama + konteks | ~2-5 detik |
| **3** | Tidak ada konteks (info query) | Jawaban \"informasi belum tersedia\" | < 5ms |
| **4** | Non-info tanpa konteks | Panggil Ollama dengan history | ~2-5 detik |

### 3.3 Alur Knowledge (BM25 + Chunks)

```
Pertanyaan masuk
       |
       v
BM25+ Document Chunks
(dokumen diupload via Admin Panel, di-chunk)
       |
       v
Hasil: konteks dokumen untuk Ollama (atau kosong jika tidak ada match)
```

### 3.4 Alur Upload Dokumen (Admin)

```
Admin upload file (PDF / DOCX / TXT)
         │
         ▼
┌─────────────────────────────────┐
│ extract_text()                  │
│ PDF → pypdf                     │
│ DOCX → python-docx              │
│ TXT → langsung baca             │
└───────────────┬─────────────────┘
                │ teks mentah
                ▼
┌─────────────────────────────────┐
│ chunk_text()                    │
│ - Bagi per paragraf/bullet + kalimat              │
│ - Max 200 kata per chunk        │
│ - Overlap 60 kata antar chunk   │
│ - Filter chunk < 3 kata         │
└───────────────┬─────────────────┘
                │ list[chunk_text]
                ▼
┌─────────────────────────────────┐
│ Simpan ke PostgreSQL             │
│ knowledge_documents             │
│ knowledge_chunks                │
└───────────────┬─────────────────┘
                │
                ▼
┌─────────────────────────────────┐
│ Rebuild BM25Plus index di RAM   │
│ (indeks ulang semua chunks)     │
└─────────────────────────────────┘
```

### 3.5 Alur TTS (Text-to-Speech)

```
Teks respons dari LLM
         │
         ▼
┌─────────────────────────────────┐
│ TTSService.speak()              │
│ Jika real_enabled=true:         │
│   Jalankan piper.exe (binary)   │
│   Input: teks via stdin         │
│   Output: file .wav             │
│   Model: id_ID-news_tts-medium  │
│   (Bahasa Indonesia)            │
└───────────────┬─────────────────┘
                │ path: audio/<session>-<ts>.wav
                ▼
┌─────────────────────────────────┐
│ Browser minta GET /audio/xxx.wav│
│ <audio>.play()                  │
│ Saat audio selesai → hideSpeech │
│ (bubble teks hilang dengan TTS) │
└─────────────────────────────────┘
```

### 3.6 Alur WhatsApp (Belum Aktif)

```
Tamu: "Saya mau ketemu Pak Budi"
         │
         ▼
[LLM detect intent: request_contact_employee]
[target_employee: "Pak Budi"]
         │
         ▼
WhatsAppService.notify_employee()
POST http://localhost:9000/notify
{
  "session_id": "xxx",
  "employee_name": "Pak Budi",
  "message": "Ada tamu di lobby atas nama Visitor"
}
         │
         ▼
Karyawan terima notifikasi WhatsApp
```

---

## 4. TECH STACK LENGKAP

### 4.1 Backend Framework

#### **FastAPI** (Python)
- **Versi:** latest via pip
- **Kegunaan:** Web framework untuk membuat REST API. Semua komunikasi antara browser kiosk dan otak sistem (orchestrator) melewati FastAPI.
- **Kenapa FastAPI?** Mendukung `async/await` secara native — penting karena sistem perlu menjalankan LLM, TTS, dan database *secara paralel* tanpa saling menunggu. Dokumentasi API otomatis tersedia di `http://localhost:8000/docs`.
- **File:** `app/main.py`

#### **Uvicorn**
- **Kegunaan:** ASGI server — program yang menjalankan FastAPI. Seperti Apache/Nginx tapi untuk Python async. Mode `--reload` memuat ulang kode otomatis saat file diubah (sangat berguna saat development).
- **Perintah:** `uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload`

#### **Pydantic / pydantic-settings**
- **Kegunaan:** Validasi data otomatis. Setiap request ke API divalidasi strukturnya — jika frontend kirim tipe data salah, FastAPI langsung tolak dengan error 422. `pydantic-settings` dipakai untuk membaca file `.env` ke class `Settings`.
- **File:** `app/models.py`, `app/config.py`

---

### 4.2 AI / LLM

#### **Ollama**
- **Port:** `localhost:11434`
- **Model aktif:** `llama3.2:3b`
- **Kegunaan:** Menjalankan Large Language Model (LLM) secara lokal di hardware kiosk. Ollama adalah "engine" yang memuat model AI ke VRAM dan melayani request teks.
- **Kenapa Ollama?** Gratis, berjalan offline, mendukung banyak model open-source (Qwen, Mistral, LLaMA, dll.), dan punya API yang mirip OpenAI sehingga mudah ditukar modelnya.
- **Model llama3.2:3b:** Model 3 miliar parameter yang ringan, cocok untuk inferensi lokal, dan memadai untuk tugas resepsionis virtual.
- **Konfigurasi:** `num_predict=120`, `temperature=0.2`, `num_ctx=2048`
- **File:** `app/services/llm.py`

---

### 4.3 Speech-to-Text (STT)

#### **Browser Web Speech API** *(Mode Aktif)*
- **Kegunaan:** Mentranskripsi suara tamu langsung di browser menggunakan kemampuan built-in Chrome/Edge. Teks hasil transkripsi dikirim sebagai teks biasa ke backend.
- **Keunggulan:** Gratis, tidak perlu install apapun, bekerja real-time.
- **Kelemahan:** Memerlukan internet (Chrome mengirim audio ke server Google), kualitas tergantung browser.

#### **OpenAI Whisper / faster-whisper** *(Direncanakan, Belum Aktif)*
- **Status:** `VR_STT_REAL_ENABLED=false` (dimatikan)
- **Kegunaan (jika diaktifkan):** Transkripsi audio offline. Browser merekam suara via `MediaRecorder API`, lalu upload file audio ke endpoint `POST /stt/transcribe`, dan Whisper yang berjalan lokal melakukan transkripsi.
- **Library:** `faster-whisper` (implementasi Whisper yang 4x lebih cepat dengan CTranslate2)
- **File:** `app/services/stt.py`

---

### 4.4 Text-to-Speech (TTS)

#### **Piper TTS** *(Aktif)*
- **Binary:** `piper/piper/piper.exe`
- **Model:** `piper/id_ID-news_tts-medium.onnx` (63MB, Bahasa Indonesia)
- **Kegunaan:** Mengubah teks respons menjadi suara dalam Bahasa Indonesia. Teks dikirim ke `piper.exe` via stdin, output berupa file `.wav` yang disimpan di folder `audio/`.
- **Kenapa Piper?** Berjalan 100% offline, suara natural untuk Bahasa Indonesia (model `news_tts`), sangat cepat (RTF ~0.09 artinya 1 detik teks = 0.09 detik proses).
- **Integrasi asyncio:** Piper dijalankan di thread terpisah via `asyncio.to_thread()` agar tidak memblokir event loop FastAPI.
- **Windows flag:** `CREATE_NEW_PROCESS_GROUP` agar proses Piper tidak terbunuh saat uvicorn hot-reload.
- **File:** `app/services/tts.py`

#### **Browser TTS** *(Fallback)*
- **Kegunaan:** Jika file WAV dari Piper gagal dimuat atau Piper dimatikan, browser menggunakan `SpeechSynthesisUtterance` (built-in browser) sebagai cadangan.
- **File:** `app/static/ui.html` — fungsi `speakBrowser()`

---

### 4.5 Knowledge Base (Basis Pengetahuan)

#### **BM25Plus + Document Chunks**
- **Library:** `rank_bm25` (BM25Plus)
- **Kegunaan:** Mencari informasi di dokumen yang diupload admin (PDF/DOCX/TXT). Dokumen di-chunk menjadi potongan kecil (200 kata dengan overlap 60 kata), lalu diindeks menggunakan algoritma BM25Plus di RAM.
- **Kenapa BM25Plus (bukan BM25Okapi)?** `BM25Okapi` bisa menghasilkan skor negatif untuk corpus kecil. `BM25Plus` menjamin skor ≥ 0 — lebih stabil untuk corpus dokumen yang berkembang perlahan.
- **Kenapa BM25 (bukan embedding vector)?** BM25 tidak perlu model embedding (hemat RAM/GPU), deterministik (hasil selalu sama), dan sangat efisien untuk pencarian kata kunci relevan.
- **Storage:** Chunks disimpan permanen di PostgreSQL (`knowledge_chunks` table). Index BM25 dibangun ulang di RAM setiap kali server restart atau dokumen berubah.
- **File:** `app/services/knowledge.py`, `app/services/chunker.py`

---

### 4.6 Database

#### **PostgreSQL**
- **Port:** `localhost:5432`
- **Database:** `virtual_receptionist2`
- **User:** `postgres`
- **Kegunaan:** Menyimpan semua data persisten:
  - `sessions` — log setiap sesi tamu (nama, waktu mulai/selesai, alasan selesai)
  - `messages` — histori percakapan per sesi (user + assistant turns)
  - `knowledge_documents` — metadata dokumen yang diupload
  - `knowledge_chunks` — potongan teks dari setiap dokumen (untuk BM25)
- **Library Python:** `asyncpg` (driver PostgreSQL async — tidak memblokir event loop)
- **Auto-schema:** Tabel dibuat otomatis saat `VR_DATABASE_AUTO_INIT_SCHEMA=true`
- **File:** `app/services/db.py`

#### **InMemoryDatabaseService** *(Fallback)*
- **Kegunaan:** Jika PostgreSQL tidak tersedia, sistem beralih ke penyimpanan di RAM (data hilang saat server restart). Berguna untuk development tanpa PostgreSQL.
- **File:** `app/services/db.py`

---

### 4.7 Frontend / UI

#### **HTML + CSS + Vanilla JavaScript** (Single File)
- **File:** `app/static/ui.html`
- **Kegunaan:** Tampilan kiosk yang dijalankan di browser. Tidak menggunakan framework (React/Vue) agar ringan dan bisa berjalan di browser kiosk sederhana.
- **Fitur UI:**
  - Tampilan sambutan dengan nama perusahaan
  - Bubble teks percakapan (muncul saat AI berbicara, hilang saat audio selesai)
  - Input teks manual (alternatif suara)
  - Tombol mikrofon (Web Speech API)
  - Admin Panel (Dokumen + Face Registry)
    - Tab Dokumen: upload/delete PDF/DOCX/TXT
    - Tab Face Registry: daftar wajah terdaftar

---

### 4.8 Document Chunking

#### **pypdf**
- **Kegunaan:** Membaca file PDF dan mengekstrak teks mentah.
- **File:** `app/services/chunker.py`

#### **python-docx**
- **Kegunaan:** Membaca file Microsoft Word (.docx) dan mengekstrak teks per paragraf.
- **File:** `app/services/chunker.py`

#### **python-multipart**
- **Kegunaan:** Memungkinkan FastAPI menerima upload file (`multipart/form-data`). Dibutuhkan untuk endpoint `POST /admin/documents`.

---

### 4.9 Live Search

#### **duckduckgo-search (DDGS)**
- **Kegunaan:** Jika tamu bertanya tentang informasi real-time yang tidak ada di dokumen (misal: berita terkini, harga saham), sistem bisa mencari via DuckDuckGo.
- **Status di project ini:** Aktif (`VR_LIVE_SEARCH_ENABLED=true`) tapi hanya dipanggil jika query benar-benar butuh data live (tidak untuk pertanyaan tentang perusahaan).
- **Konfigurasi:** `max_results=2`, `timeout=2s` (batas ketat agar tidak memperlambat respons)
- **File:** `app/services/live_search.py`

---

### 4.10 WhatsApp Integration

#### **httpx** + WhatsApp Bridge Service
- **Status:** Direncanakan, belum aktif (`VR_WHATSAPP_REQUIRED=false`)
- **Kegunaan:** Saat tamu ingin menemui karyawan tertentu, sistem kirim notifikasi WhatsApp ke karyawan via service pihak ketiga (misal: WA Gateway di `localhost:9000`).
- **Library:** `httpx` (HTTP client async untuk Python)
- **File:** `app/services/wa.py`

---

### 4.11 LRU Cache (In-Memory)

#### **Custom `_LRUCache` class**
- **Kegunaan:** Menyimpan 64 respons terakhir dari Ollama di RAM. Jika tamu yang berbeda menanyakan pertanyaan yang sama (atau mirip), sistem mengembalikan jawaban dari cache tanpa memanggil Ollama lagi.
- **Normalisasi cache key:** Teks di-lowercase, tanda baca dihapus, spasi di-collapse — sehingga "Produk apa?" dan "produk apa" dianggap query yang sama.
- **File:** `app/services/llm.py`

---

## 5. STATUS PROGRESS FITUR

### ✅ Selesai (Production-ready)

| Fitur | Detail |
|-------|--------|
| **FastAPI Backend** | Semua route utama berjalan, validasi input, error handling |
| **State Machine** | 6 state (BOOTING → IDLE → FACE_DETECTED → CONVERSING → PROCESSING_ACTION → SESSION_END) |
| **Percakapan** | Pipeline lengkap: STT → Knowledge → LLM → TTS → DB |
| **Knowledge Documents** | Dokumen + chunk BM25 sebagai konteks |
| **BM25+ Document Search** | Upload PDF/DOCX/TXT, chunking, BM25Plus index, search API |
| **Piper TTS** | Bahasa Indonesia, model `news_tts-medium`, output WAV, async |
| **PostgreSQL** | Semua tabel auto-init, session log, conversation history, chunks |
| **Admin Panel** | Tab Dokumen + Tab Face Registry |
| **Speech Bubble Sync** | Bubble teks hilang tepat saat audio TTS selesai diputar |
| **LRU Cache** | 64 entry, normalisasi otomatis, Grounding Ollama untuk query duplikat |
| **LLM Tier System** | 4-tier: deterministik → salam → konteks dokumen → Ollama |
| **Health Check API** | `GET /system/health` — status semua service |
| **InMemory Fallback DB** | Berjalan tanpa PostgreSQL untuk development |

### 🚧 Belum Selesai / Planned

| Fitur | Keterangan |
|-------|-----------|
| **Admin Authentication** | `VR_ADMIN_TOKEN` belum diimplementasi. Admin panel saat ini bisa diakses siapa saja yang tahu cara membuka overlay. Perlu header `X-Admin-Token` di semua route `/admin/*`. |
| **Real Whisper STT** | `VR_STT_REAL_ENABLED=false`. Browser Web Speech API masih dipakai. Perlu endpoint `POST /stt/transcribe` yang menerima blob audio dari `MediaRecorder`. |
| **WhatsApp Integration** | Service di `localhost:9000` belum ada. `VR_WHATSAPP_REQUIRED=false`. Kode sudah siap di `wa.py`, tinggal jalankan WA Gateway. |
| **Visitor Log UI** | Data sesi sudah tersimpan di PostgreSQL tapi belum ada tab di Admin Panel untuk melihatnya. |
| **Face Recognition (Real)** | Saat ini `face.py` hanya simulasi. Perlu kamera + library `face_recognition` / `deepface`. |
| **Proximity Sensor** | Endpoint `/vision/proximity-detect` sudah ada tapi perlu hardware sensor atau kamera depth. |
| **Kiosk Mode** | Belum ada konfigurasi untuk fullscreen auto-start di Windows/Linux kiosk. |

---

## 6. STRUKTUR FOLDER PROJECT

```
VR/
├── .env                        # Konfigurasi environment (tidak di-commit ke git)
├── pyproject.toml              # Dependency list
├── README.md                   # Dokumentasi singkat
├── WORKFLOW.md                 # File ini
│
├── app/                        # Source code utama
│   ├── main.py                 # FastAPI app, semua route/endpoint
│   ├── orchestrator.py         # Koordinator semua service (otak sistem)
│   ├── state_machine.py        # Finite state machine (BOOTING/IDLE/CONVERSING/dll)
│   ├── models.py               # Pydantic models (request/response schema)
│   ├── config.py               # Settings dari .env
│   │
│   ├── services/
│   │   ├── db.py               # PostgreSQL + InMemory database abstraction
│   │   ├── knowledge.py        # BM25Plus document search + chunk context
│   │   ├── chunker.py          # PDF/DOCX/TXT extractor + text chunking
│   │   ├── llm.py              # Ollama LLM client + LRU cache + tier routing
│   │   ├── tts.py              # Piper TTS (text → WAV file)
│   │   ├── stt.py              # Whisper STT (audio → text)
│   │   ├── face.py             # Face recognition (simulasi)
│   │   ├── live_search.py      # DuckDuckGo live search
│   │   └── wa.py               # WhatsApp notification client
│   │
│   └── static/
│       └── ui.html             # Seluruh UI kiosk (HTML + CSS + JS, single file)
│
├── data/
│
├── piper/                      # Piper TTS binary + model
│   ├── piper/
│   │   └── piper.exe           # Binary Piper TTS (Windows)
│   └── id_ID-news_tts-medium.onnx   # Model suara Bahasa Indonesia (63MB)
│
├── audio/                      # Output WAV dari Piper (dibuat otomatis)
│   └── <session_id>-<timestamp>.wav
│
└── scripts/
    └── reset-postgres-password.ps1
```

---

## 7. KONFIGURASI (.env)

```dotenv
# ── LLM ──────────────────────────────────────
VR_OLLAMA_MODEL=llama3.2:3b         # Model LLM yang dipakai
VR_OLLAMA_TIMEOUT_SECONDS=12        # Batas waktu tunggu Ollama (detik)
VR_LLM_ANSWER_MODE=always            # always=Ollama jawab

# ── Knowledge ────────────────────────────────

# ── Live Search ──────────────────────────────
VR_LIVE_SEARCH_MAX_RESULTS=2        # Jumlah hasil DuckDuckGo
VR_LIVE_SEARCH_TIMEOUT_SECONDS=2    # Batas waktu search (detik)

# ── TTS (Text-to-Speech) ─────────────────────
VR_TTS_REAL_ENABLED=true            # true = pakai Piper, false = browser TTS saja
VR_TTS_OUTPUT_DIR=audio             # Folder output file WAV
VR_TTS_PIPER_EXECUTABLE=piper/piper/piper.exe
VR_TTS_PIPER_MODEL_PATH=piper/id_ID-news_tts-medium.onnx

# ── Session ───────────────────────────────────
VR_SESSION_TIMEOUT_SECONDS=300      # Auto-end sesi setelah 5 menit idle

# ── Database ─────────────────────────────────
VR_DATABASE_NAME=virtual_receptionist2
# (host, port, user, password default: localhost:5432, postgres/postgres)
```

---

## 8. ARSITEKTUR REKOMENDASI

Dokumen ini menjelaskan **arsitektur implementasi aktif** pada codebase saat ini.

Untuk referensi desain pipeline target yang lebih ringkas dan teroptimasi (FastAPI + Ollama + PostgreSQL + pgvector, dengan TTS asynchronous), lihat:

- [ARSITEKTUR_ALUR_SISTEM_OLLAMA.md](ARSITEKTUR_ALUR_SISTEM_OLLAMA.md)

---

## CATATAN DEVELOPER

### Cara Menjalankan Server
```powershell
cd C:\laragon\www\VR
.venv\Scripts\Activate.ps1
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

### Cek Status Semua Service
```powershell
Invoke-RestMethod "http://localhost:8000/system/health" | ConvertTo-Json -Depth 5
```

### Akses UI Kiosk
```
http://localhost:8000/ui
```

### Akses Dokumentasi API (Swagger)
```
http://localhost:8000/docs
```

### Urutan Prioritas Pengembangan Selanjutnya
1. **Admin Authentication** — kebutuhan keamanan mendasar sebelum deploy
2. **Visitor Log UI** — tampilkan histori di admin panel
3. **WhatsApp Integration** — fitur utama yang belum bisa dipakai
4. **Real Whisper STT** — untuk kiosk tanpa keyboard
5. **Face Recognition** — identifikasi tamu yang sudah dikenal





