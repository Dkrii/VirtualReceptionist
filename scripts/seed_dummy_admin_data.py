from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import httpx
from fastapi.testclient import TestClient

from app.main import app, settings


def _headers() -> dict[str, str]:
    key = str(getattr(settings, "admin_api_key", "")).strip()
    return {"X-Admin-Key": key} if key else {}


def _normalize_base_url(value: str) -> str:
    base_url = str(value or "").strip().rstrip("/")
    if not base_url:
        return "http://localhost:8000"
    if "://" not in base_url:
        base_url = f"http://{base_url}"
    return base_url


def _raise_for_status(action: str, response: Any) -> None:
    if int(response.status_code) < 400:
        return
    raise RuntimeError(f"{action} failed: {response.status_code} {response.text}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Seed dummy documents and FAQs through admin endpoints for QA testing.",
    )
    parser.add_argument(
        "--clear-first",
        action="store_true",
        help="Delete existing admin documents and FAQs before seeding.",
    )
    parser.add_argument(
        "--dummy-dir",
        default="data/dummy_uploads",
        help="Directory containing dummy txt files and dummy_faqs.json",
    )
    parser.add_argument(
        "--base-url",
        default="http://localhost:8000",
        help="Target running API server. Default: http://localhost:8000",
    )
    parser.add_argument(
        "--in-process",
        action="store_true",
        help="Use FastAPI TestClient instead of calling a running server.",
    )
    parser.add_argument(
        "--faqs-only",
        action="store_true",
        help="Seed FAQ data only.",
    )
    parser.add_argument(
        "--docs-only",
        action="store_true",
        help="Seed document data only.",
    )
    args = parser.parse_args()
    if args.faqs_only and args.docs_only:
        raise ValueError("--faqs-only and --docs-only cannot be used together")

    seed_docs = not bool(args.faqs_only)
    seed_faqs = not bool(args.docs_only)

    dummy_dir = Path(args.dummy_dir).resolve()
    faq_file = dummy_dir / "dummy_faqs.json"
    doc_files = sorted(dummy_dir.glob("dummy_*.txt"))
    if seed_faqs and not faq_file.exists():
        raise FileNotFoundError(f"Missing FAQ seed file: {faq_file}")
    if seed_docs and not doc_files:
        raise FileNotFoundError(f"No dummy txt files found in: {dummy_dir}")

    faq_items: list[dict[str, Any]] = []
    if seed_faqs:
        with faq_file.open("r", encoding="utf-8") as fh:
            raw_faq_items = json.load(fh)
        if not isinstance(raw_faq_items, list):
            raise ValueError("dummy_faqs.json must contain a list")
        faq_items = raw_faq_items

    headers = _headers()
    base_url = _normalize_base_url(args.base_url)
    summary: dict[str, object] = {
        "clear_first": bool(args.clear_first),
        "dummy_dir": str(dummy_dir),
        "target": "in-process" if args.in_process else base_url,
        "seed_docs": seed_docs,
        "seed_faqs": seed_faqs,
        "uploaded_docs": [],
        "created_faqs": 0,
    }

    client_cm = TestClient(app) if args.in_process else httpx.Client(
        base_url=base_url,
        timeout=60.0,
        follow_redirects=True,
    )
    with client_cm as client:
        verify = client.get("/admin/auth/verify", headers=headers)
        _raise_for_status("Admin auth", verify)

        if args.clear_first:
            docs_now = client.get("/admin/documents", headers=headers).json() if seed_docs else []
            faqs_now = client.get("/admin/faqs?active_only=false", headers=headers).json() if seed_faqs else []
            for doc in docs_now:
                resp = client.delete(f"/admin/documents/{doc['doc_id']}", headers=headers)
                _raise_for_status(f"Delete document {doc['doc_id']}", resp)
            for faq in faqs_now:
                resp = client.delete(f"/admin/faqs/{faq['faq_id']}", headers=headers)
                _raise_for_status(f"Delete FAQ {faq['faq_id']}", resp)
            summary["cleared_docs"] = len(docs_now)
            summary["cleared_faqs"] = len(faqs_now)

        if seed_docs:
            for path in doc_files:
                files = {"file": (path.name, path.read_bytes(), "text/plain")}
                data = {
                    "category": "dummy-testing",
                    "department": "QA",
                    "floor": "Mixed",
                    "tags": "dummy,qa,chunking",
                }
                resp = client.post("/admin/documents", headers=headers, files=files, data=data)
                _raise_for_status(f"Upload document {path.name}", resp)
                if int(resp.status_code) != 201:
                    raise RuntimeError(f"Upload document {path.name} returned unexpected status {resp.status_code}")
                doc = resp.json()
                preview = client.get(
                    f"/admin/documents/{doc['doc_id']}/preview?limit_chunks=3",
                    headers=headers,
                )
                _raise_for_status(f"Preview document {doc['doc_id']}", preview)
                preview_chunks = preview.json().get("preview_chunks", [])
                summary["uploaded_docs"].append(
                    {
                        "name": doc.get("name"),
                        "doc_id": doc.get("doc_id"),
                        "total_chunks": doc.get("total_chunks"),
                        "preview_chunk_count": len(preview_chunks),
                    }
                )

        created_faqs = 0
        if seed_faqs:
            for item in faq_items:
                payload = {
                    "question": str(item.get("question", "")).strip(),
                    "answer": str(item.get("answer", "")).strip(),
                    "keywords": [str(v).strip() for v in (item.get("keywords") or []) if str(v).strip()],
                    "is_active": bool(item.get("is_active", True)),
                }
                if not payload["question"] or not payload["answer"]:
                    continue
                resp = client.post("/admin/faqs", headers=headers, json=payload)
                _raise_for_status(f"Create FAQ {payload['question']}", resp)
                if int(resp.status_code) != 201:
                    raise RuntimeError(f"Create FAQ {payload['question']} returned unexpected status {resp.status_code}")
                created_faqs += 1

        docs_after = client.get("/admin/documents", headers=headers).json()
        faqs_after = client.get("/admin/faqs?active_only=false", headers=headers).json()
        summary["created_faqs"] = created_faqs
        summary["after_counts"] = {
            "documents": len(docs_after),
            "faqs": len(faqs_after),
        }

    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
