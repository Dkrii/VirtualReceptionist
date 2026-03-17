# Virtual Receptionist — Catatan Progres
**Tanggal:** 4 Maret 2026  
**Stack:** FastAPI · Ollama (llama3.2:3b) · PostgreSQL · BM25 · Browser TTS · Web UI

---

## Status Sistem Saat Ini

| Komponen | Status | Catatan |
|---|---|---|
| FastAPI server | ✅ Jalan | `http://localhost:8000` |
| Ollama LLM | ✅ Jalan | model `llama3.2:3b` |
| PostgreSQL | ✅ Jalan | db `virtual_receptionist2` |
| BM25 Knowledge | ✅ Aktif | chunks dokumen (tanpa FAQ) |
| Browser TTS | ✅ Aktif | Piper dinonaktifkan |
| WhatsApp | ⚠️ Tidak aktif | Non-critical, service unreachable |
| Kamera / Mic | ✅ (stub) | Health check lulus, belum verifikasi hardware nyata |

---

## Yang Sudah Dikerjakan Hari Ini

### 1. Performa LLM
- Timeout naik: 20s → **45s** (anti false-timeout saat cold start)
- `keep_alive`: 10m → **30m** (model tetap di RAM lebih lama)
- `num_predict`: 80 → **60** token (generasi lebih cepat)
- Live search timeout: 12s → **5s** (potong worst-case latency)
- **Warmup otomatis** saat server start → model sudah dimuat sebelum user pertama

### 2. Bug Fix & Audit (10 item)
| Kode | Masalah | Solusi |
|---|---|---|
| F4 🔴 | Admin endpoint terbuka tanpa auth | Header `X-Admin-Key` wajib di semua `/admin/*` dan `/system/reset` — aktifkan via `VR_ADMIN_API_KEY` di `.env` |
| L2 🟠 | State machine stuck jika user pergi tanpa pamit | Watchdog background task (cek tiap 30s, auto `force_reset` jika timeout) |
| F3 🟠 | `TimeoutError` handler bisa crash HTTP 500 | Bungkus `end_session` dengan `try/except` di handler timeout |
| L3 🟠 | `force_reset` tidak aman saat LLM sedang berjalan | Flag `_reset_requested` mencegah tulis ke session yang sudah di-reset |
| E1 🟠 | Latency worst-case bisa 57 detik | Live search timeout dipotong ke 5s |
| E3 🟢 | LRU cache tidak diinvalidasi setelah dokumen diubah | `clear_cache()` dipanggil tiap update/delete dokumen |
| L1 🟢 | Dead code `bool(grounded_answer)` di `can_skip_history` | Dihapus |
| F5 🟢 | False positive end-session ("selesai", "cukup" dalam kalimat biasa) | Pattern diperketat — hanya match kata tunggal |
| E4 🟢 | Browser TTS stuck "Berbicara..." saat tab disembunyikan | `visibilitychange` handler + `speechSynthesis.cancel()` |
| P1/P2/P3 🟢 | `ensure_future`, timeout client-level, DB pool kecil | `create_task`, timeout per-request, pool min/max: 2/10 |

### 3. UI / Avatar
- Coba 3D model `.glb` via `<model-viewer>` → dikembalikan ke video `1.mp4`
- Video avatar dengan `mix-blend-mode: screen` (background transparan)
- `idleBreath` animasi aktif saat idle, glow saat berbicara

---

## Konfigurasi Penting (.env)

```env
VR_OLLAMA_MODEL=llama3.2:3b
VR_OLLAMA_TIMEOUT_SECONDS=45
VR_TTS_REAL_ENABLED=false        # browser TTS aktif
VR_ADMIN_API_KEY=                # kosong = auth OFF (isi untuk produksi)
VR_DATABASE_NAME=virtual_receptionist2
```

---

## Yang Belum Dikerjakan

- [ ] Microphone health check nyata (masih stub, selalu `true`)
- [ ] WhatsApp service integration
- [ ] Multi-kiosk / multi-session support
- [ ] TTS suara Bahasa Indonesia yang lebih natural (Piper atau ElevenLabs)

---

## File Utama yang Diubah Hari Ini

```
app/config.py          — admin_api_key, timeout, pool size
app/main.py            — auth guard, timeout fix, cache invalidation, validasi input
app/orchestrator.py    — watchdog, _reset_requested flag, dead code cleanup
app/services/llm.py    — clear_cache(), per-request timeout, false-positive fix
app/static/ui.html     — video avatar, visibilitychange handler
```
