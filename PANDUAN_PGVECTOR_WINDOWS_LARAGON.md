# Panduan Aktivasi pgvector (Windows + Laragon)

Dokumen ini menjelaskan cara mengaktifkan **pgvector murni** pada PostgreSQL Windows (Laragon) agar health `vector_db` berubah dari mode fallback menjadi `pgvector ready`.

---

## 1) Kondisi Saat Ini

Pada mesin ini, backend sudah berjalan dengan fallback vector (`float8[]`) dan retrieval tetap berfungsi.

Target panduan ini:

- Extension `vector` tersedia di PostgreSQL.
- Kolom `knowledge_chunks.embedding` bertipe `vector` aktif.
- Endpoint health menampilkan: `pgvector ready (...)`.

---

## 2) Cek PostgreSQL yang Dipakai Laragon

Jalankan PowerShell:

```powershell
Get-ChildItem C:\laragon\bin\postgresql -Directory | Select-Object Name
```

Pilih folder versi aktif, misalnya:

- `C:\laragon\bin\postgresql\postgresql-16`

Set variabel agar perintah berikutnya konsisten:

```powershell
$PG_HOME = "C:\laragon\bin\postgresql\postgresql-16"
$PG_BIN = Join-Path $PG_HOME "bin"
$PG_LIB = Join-Path $PG_HOME "lib"
$PG_EXT = Join-Path $PG_HOME "share\extension"
```

---

## 3) Verifikasi pgvector Belum Tersedia (Baseline)

```powershell
& "$PG_BIN\psql.exe" -U postgres -d virtual_receptionist2 -c "SELECT version();"
& "$PG_BIN\psql.exe" -U postgres -d virtual_receptionist2 -c "SELECT name FROM pg_available_extensions WHERE name='vector';"
& "$PG_BIN\psql.exe" -U postgres -d virtual_receptionist2 -c "SELECT extname FROM pg_extension WHERE extname='vector';"
```

Jika `pg_available_extensions` kosong, berarti binary pgvector belum terpasang di instalasi PostgreSQL Anda.

---

## 4) Install Binary pgvector (Windows)

Anda membutuhkan paket pgvector **yang cocok** dengan:

- Major version PostgreSQL (contoh 15/16/17)
- Arsitektur Windows (x64)
- Toolchain build PostgreSQL Anda

File yang dibutuhkan minimal:

- `vector.dll`
- `vector.control`
- `vector--*.sql` (satu atau lebih file migrasi)

Setelah mendapatkan paket yang sesuai, salin file ke lokasi PostgreSQL Laragon:

```powershell
$SRC = "D:\pgvector-windows-package"
Copy-Item "$SRC\vector.dll" "$PG_LIB\vector.dll" -Force
Copy-Item "$SRC\vector.control" "$PG_EXT\vector.control" -Force
Copy-Item "$SRC\vector--*.sql" "$PG_EXT\" -Force
```

> Jika nama file berbeda, sesuaikan pattern di atas.

---

## 5) Restart PostgreSQL Laragon

Lakukan restart service PostgreSQL dari Laragon (Stop lalu Start), atau restart Laragon.

Tujuan restart: PostgreSQL memuat extension files yang baru disalin.

---

## 6) Aktivasi Extension di Database

```powershell
& "$PG_BIN\psql.exe" -U postgres -d virtual_receptionist2 -c "CREATE EXTENSION IF NOT EXISTS vector;"
& "$PG_BIN\psql.exe" -U postgres -d virtual_receptionist2 -c "SELECT extname, extversion FROM pg_extension WHERE extname='vector';"
```

Jika berhasil, extension `vector` akan muncul di query kedua.

---

## 7) Sinkronisasi Schema Aplikasi

Jalankan API sekali agar auto-init schema memastikan kolom/index vector terbentuk:

```powershell
c:/laragon/www/VR/.venv/Scripts/python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Atau jika server sudah aktif, cukup restart server sekali.

---

## 8) Verifikasi Akhir

### 8.1 Verifikasi SQL

```powershell
& "$PG_BIN\psql.exe" -U postgres -d virtual_receptionist2 -c "SELECT column_name, udt_name FROM information_schema.columns WHERE table_name='knowledge_chunks' AND column_name IN ('embedding','embedding_arr','embedding_dim') ORDER BY column_name;"
& "$PG_BIN\psql.exe" -U postgres -d virtual_receptionist2 -c "SELECT indexname FROM pg_indexes WHERE tablename='knowledge_chunks' AND indexname LIKE '%embedding%';"
```

### 8.2 Verifikasi API

```powershell
Invoke-RestMethod "http://127.0.0.1:8000/system/health" | ConvertTo-Json -Depth 6
```

Ekspektasi pada service `vector_db`:

- `ok: true`
- `detail` berisi `pgvector ready (...)`

---

## 9) Troubleshooting

### A. `CREATE EXTENSION vector` gagal: file tidak ditemukan

Penyebab: file extension tidak berada pada folder PostgreSQL yang benar.

Solusi:

- Pastikan `vector.control` dan `vector--*.sql` ada di `$PG_EXT`
- Pastikan `vector.dll` ada di `$PG_LIB`
- Restart PostgreSQL setelah copy

### B. `could not load library ... vector.dll`

Penyebab: binary pgvector tidak kompatibel dengan versi PostgreSQL/arsitektur.

Solusi:

- Ganti paket pgvector yang match major PostgreSQL Anda
- Pastikan x64 untuk PostgreSQL x64

### C. Health tetap fallback walau extension sudah terpasang

Langkah cek:

```powershell
& "$PG_BIN\psql.exe" -U postgres -d virtual_receptionist2 -c "SELECT extname FROM pg_extension WHERE extname='vector';"
& "$PG_BIN\psql.exe" -U postgres -d virtual_receptionist2 -c "SELECT column_name, udt_name FROM information_schema.columns WHERE table_name='knowledge_chunks' AND column_name='embedding';"
```

Jika extension ada tapi kolom `embedding` belum ada:

- Restart API sekali (auto schema migration akan menambah kolom)

---

## 10) Catatan Penting

- Kode saat ini sudah aman: bila pgvector tidak tersedia, sistem tetap berjalan dengan fallback `float8[]`.
- Setelah pgvector aktif, backend otomatis menggunakan jalur similarity operator `<=>` dan index HNSW.
- Tidak perlu mengubah endpoint API frontend/backend untuk beralih dari fallback ke pgvector.
