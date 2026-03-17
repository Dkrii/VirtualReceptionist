# Rekomendasi Arsitektur Alur Sistem

## Virtual AI Receptionist Berbasis Ollama

Pada sistem Virtual AI Receptionist yang menggunakan model Llama 3.2 3B, kecepatan respons tidak hanya ditentukan oleh model yang digunakan, tetapi juga oleh **alur pemrosesan (pipeline) sistem**.

Agar sistem mampu memberikan respons secara cepat dan efisien, diperlukan desain arsitektur pemrosesan yang terstruktur serta meminimalkan proses yang tidak diperlukan.

Dokumen ini merangkum alur sistem yang direkomendasikan untuk implementasi pada proyek yang menggunakan **FastAPI, Ollama, PostgreSQL, serta vector retrieval menggunakan pgvector**.

---

## Arsitektur Alur Sistem

Secara umum, alur sistem dapat digambarkan sebagai berikut:

```text
User Input
   │
   ▼
Speech-to-Text (STT)
   │
   ▼
Query Preprocessing
   │
   ▼
Knowledge Retrieval (Vector Database)
   │
   ▼
Prompt Builder
   │
   ▼
LLM Processing (Llama 3.2 3B)
   │
   ▼
Text Response
   │
   ▼
Text-to-Speech (TTS - Asynchronous)
```

Pada arsitektur ini terdapat satu prinsip penting:

**Proses Text-to-Speech (TTS) harus dijalankan secara asynchronous agar tidak memperlambat waktu respons sistem.**

---

## 1. Lapisan Input Pengguna

Pengguna berinteraksi dengan sistem menggunakan input suara.

Alur prosesnya:

```text
Microphone Input
↓
Speech-to-Text (Whisper Tiny)
↓
Text Query
```

Model STT yang digunakan:

```python
whisper_model = "tiny"
```

Model ini dipilih karena memiliki ukuran kecil dan mampu memberikan hasil transkripsi dengan latensi yang relatif rendah.

Estimasi waktu proses:

```text
± 0.5 – 1 detik
```

---

## 2. Query Preprocessing

Setelah teks diperoleh dari proses STT, sistem melakukan tahap **normalisasi dan pembersihan teks** untuk meningkatkan akurasi pencarian pengetahuan.

Contoh transformasi:

```text
Input:
"Permisi, toilet dimana ya?"

Output:
"toilet dimana"
```

Tahapan preprocessing dapat meliputi:

```text
- konversi huruf menjadi lowercase
- penghapusan kata pengisi (filler words)
- penghapusan spasi berlebih
- normalisasi struktur kalimat
```

Langkah ini penting untuk memastikan bahwa proses pencarian informasi pada database berjalan lebih efisien.

---

## 3. Knowledge Retrieval (RAG)

Sistem menggunakan pendekatan **Retrieval-Augmented Generation (RAG)** dengan penyimpanan vector embedding pada database PostgreSQL menggunakan ekstensi pgvector.

Alur proses retrieval:

```text
User Question
↓
Generate Embedding
↓
Vector Similarity Search
↓
Retrieve Top-K Knowledge Chunks
```

Konfigurasi yang direkomendasikan:

```python
knowledge_vector_top_k = 3
knowledge_vector_min_similarity = 0.35
chunk_size = 200  # token (perkiraan)
```

Jumlah **Top-K = 3** dipilih untuk menjaga keseimbangan antara relevansi informasi dan panjang konteks yang dikirimkan ke model bahasa.

Model berukuran kecil seperti Llama 3.2 3B memiliki performa optimal ketika konteks yang diberikan tidak terlalu panjang.

---

## 4. Prompt Builder

Tahap ini bertugas menyusun prompt yang akan dikirimkan ke model LLM.

Prompt harus disusun secara sederhana dan terstruktur agar model dapat memahami instruksi dengan jelas.

Contoh template prompt:

```text
SYSTEM:
Anda adalah Virtual Receptionist PT Akebono Brake Astra Indonesia.
Berikan jawaban yang singkat, jelas, dan sopan kepada pengunjung.

CONTEXT:
{knowledge_chunk}

QUESTION:
{user_question}
```

Batas panjang konteks yang disarankan:

```text
≤ 800 token
```

Pembatasan konteks ini penting untuk menjaga waktu pemrosesan model tetap rendah.

---

## 5. Pemrosesan oleh LLM

Tahap berikutnya adalah pemanggilan model bahasa melalui Ollama.

Konfigurasi yang direkomendasikan:

```python
model = "llama3.2:3b"

options = {
    "temperature": 0.2,
    "num_predict": 120,
    "num_ctx": 2048,
}
```

Alasan konfigurasi ini:

- **Temperature rendah** untuk menjaga konsistensi jawaban.
- **Output token terbatas** karena jawaban receptionist biasanya singkat.
- **Context window cukup** untuk kebutuhan RAG.

Estimasi waktu generasi respons:

```text
± 1.5 – 3 detik
```

---

## 6. Pengiriman Respons

Setelah model menghasilkan teks jawaban, sistem harus **segera mengirimkan respons ke antarmuka pengguna** tanpa menunggu proses konversi suara.

Alur yang direkomendasikan:

```text
LLM Response Generated
↓
Send Text Response to Frontend
↓
Trigger TTS Process
```

Pendekatan ini akan mengurangi latensi yang dirasakan oleh pengguna.

---

## 7. Text-to-Speech (TTS)

Proses konversi teks menjadi suara dijalankan secara **asynchronous** menggunakan fitur background task pada FastAPI.

Contoh implementasi:

```text
FastAPI BackgroundTasks
```

Alur proses:

```text
LLM Response
↓
Return Text Response
↓
Generate Audio in Background
```

Dengan pendekatan ini, waktu respons sistem tidak terpengaruh oleh durasi proses TTS.

---

## 8. Response Cache (Opsional)

Untuk meningkatkan performa sistem, dapat ditambahkan mekanisme **cache respons** terhadap pertanyaan yang sering muncul.

Contoh pertanyaan umum:

```text
- dimana toilet
- jam kerja perusahaan
- alamat perusahaan
- lokasi mushola
```

Alur cache:

```text
User Question
↓
Check Cache
↓
Jika tersedia → langsung kirim jawaban
↓
Jika tidak → lanjut ke proses RAG
```

Dengan caching, waktu respons dapat berkurang hingga:

```text
< 0.5 detik
```

---

## Target Latensi Sistem

Dengan arsitektur yang dioptimalkan, estimasi waktu respons sistem adalah sebagai berikut:

```text
Speech-to-Text          : ±1 detik
Vector Retrieval        : ±0.05 detik
LLM Generation          : ±2 detik
Text-to-Speech (async)  : tidak mempengaruhi latensi
```

Total waktu respons sistem:

```text
± 3 detik
```

Untuk sistem yang berjalan secara lokal, nilai ini sudah tergolong sangat baik.

---

## Integrasi dengan Struktur Proyek

Berdasarkan struktur proyek saat ini, implementasi modul dapat dipetakan sebagai berikut:

```text
app/services/
   stt.py
   embedding.py
   knowledge.py
   llm.py
   tts.py
   fast_path.py
```

Alur pemanggilan modul:

```text
main.py
   ↓
stt.py
   ↓
knowledge.py
   ↓
llm.py
   ↓
tts.py
```

Modul `fast_path.py` dapat dimanfaatkan untuk implementasi mekanisme cache atau routing pertanyaan yang sering muncul.

---

## Optimasi Utama yang Direkomendasikan

Tiga faktor yang paling berpengaruh terhadap kecepatan sistem adalah:

1. **Membatasi jumlah konteks RAG**

```python
top_k = 3
```

2. **Membatasi jumlah token keluaran LLM**

```python
num_predict = 120
```

3. **Menjalankan TTS secara asynchronous**

Pendekatan ini memastikan bahwa proses tambahan tidak memperlambat waktu respons sistem.

---

Secara ringkas, performa sistem AI receptionist tidak hanya bergantung pada model bahasa yang digunakan. Dengan pengaturan pipeline yang tepat, model berukuran kecil seperti Llama 3.2 3B mampu memberikan respons dalam waktu sekitar **2–3 detik**, yang memadai untuk penggunaan sebagai sistem resepsionis virtual.
