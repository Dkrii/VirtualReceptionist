# Docker Setup (Project VR)

Dokumen ini menjelaskan setup Docker terstruktur untuk Virtual AI Receptionist dengan stack penuh:

- FastAPI
- PostgreSQL + pgvector
- Ollama

## Struktur Docker

Semua artefak container dipusatkan di folder berikut:

```text
infrastructure/
  docker/
    fastapi/
      Dockerfile
    postgres/
      init.sql
    ollama/
    nginx/
      nginx.conf
    docker-compose.yml
```

File `docker-compose.yml` di root dipertahankan agar developer cukup menjalankan satu perintah dari root project.

## Quick Start

1. Pastikan Docker Desktop aktif.
2. (Opsional) salin env contoh jika belum ada:

```powershell
Copy-Item .env.docker.example .env.docker
```

3. Jalankan stack:

```powershell
docker compose up --build
```

Service yang aktif:

- `fastapi` di `http://localhost:8000`
- `postgres` di `localhost:5432`
- `ollama` di `http://localhost:11434`

## Integrasi Antar Service

Di dalam network Docker, FastAPI mengakses service dengan hostname container:

- PostgreSQL: `postgres`
- Ollama: `ollama`

Connection string Docker:

```dotenv
VR_DATABASE_URL=postgresql://postgres:postgres@postgres:5432/virtual_receptionist2?sslmode=disable
VR_OLLAMA_BASE_URL=http://ollama:11434
```

Ini memastikan pipeline RAG tetap berjalan: embedding -> vector search `knowledge_chunks` -> context retrieval -> prompt ke Ollama.

## Operasional Dasar

Lihat status:

```powershell
docker compose ps
```

Lihat log:

```powershell
docker compose logs -f fastapi
docker compose logs -f postgres
docker compose logs -f ollama
```

Stop stack:

```powershell
docker compose down
```

Reset data PostgreSQL (hapus volume):

```powershell
docker compose down -v
```

## Verifikasi pgvector

```powershell
docker compose exec postgres psql -U postgres -d virtual_receptionist2 -c "SELECT extname FROM pg_extension WHERE extname='vector';"
```

Hasil yang diharapkan: `vector`.
