"""Document ingestion and chunking utilities.

Supported formats: .txt, .pdf (via pypdf), .docx (via python-docx)
Any other extension is treated as plain UTF-8 text.

Chunking strategy:
  - Preserve logical structure first (paragraphs/bullets/headings).
  - Attach headings to following units for better context.
  - Split oversized units by sentence boundary.
  - Use overlap words to keep context continuity across chunks.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Chunk:
    index: int
    content: str


def chunk_text(text: str, chunk_size: int = 200, overlap: int = 60) -> list[Chunk]:
    """Split *text* into overlapping chunks with structure-aware units."""
    normalized = _normalize_text(text)
    if not normalized:
        return []

    units = _split_logical_units(normalized)
    if not units:
        return []

    chunks: list[Chunk] = []
    current_parts: list[str] = []
    current_words: list[str] = []
    chunk_index = 0

    def _flush() -> None:
        nonlocal current_parts, current_words, chunk_index
        content = " ".join(current_parts).strip()
        if content:
            chunks.append(Chunk(index=chunk_index, content=content))
            chunk_index += 1
        tail = current_words[-overlap:] if len(current_words) > overlap else current_words[:]
        current_parts = [" ".join(tail)] if tail else []
        current_words = tail

    for unit in units:
        unit_words = unit.split()
        if not unit_words:
            continue
        if len(unit_words) > int(chunk_size * 1.35):
            for sub in _split_oversized_unit(unit, max_words=chunk_size):
                sub_words = sub.split()
                if current_parts and len(current_words) + len(sub_words) > chunk_size:
                    _flush()
                current_parts.append(sub)
                current_words.extend(sub_words)
            continue

        if current_parts and len(current_words) + len(unit_words) > chunk_size:
            _flush()
        current_parts.append(unit)
        current_words.extend(unit_words)

    if current_parts:
        content = " ".join(current_parts).strip()
        if content:
            chunks.append(Chunk(index=chunk_index, content=content))

    return _deduplicate_chunks(chunks)


def extract_text(filename: str, data: bytes) -> str:
    """Extract plain text from an uploaded file's raw bytes."""
    suffix = Path(filename).suffix.lower()
    if suffix == ".pdf":
        return _extract_pdf(data)
    if suffix == ".docx":
        return _extract_docx(data)
    return data.decode("utf-8", errors="replace")


def _extract_pdf(data: bytes) -> str:
    try:
        import io
        import pypdf

        reader = pypdf.PdfReader(io.BytesIO(data))
        pages: list[str] = []
        for page in reader.pages:
            text = page.extract_text()
            if text and text.strip():
                pages.append(text.strip())
        return "\n\n".join(pages)
    except ImportError as exc:
        raise RuntimeError("pypdf not installed. Run: pip install pypdf") from exc


def _extract_docx(data: bytes) -> str:
    try:
        import io
        import docx  # python-docx

        doc = docx.Document(io.BytesIO(data))
        paragraphs = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
        return "\n\n".join(paragraphs)
    except ImportError as exc:
        raise RuntimeError("python-docx not installed. Run: pip install python-docx") from exc


def _normalize_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _split_logical_units(text: str) -> list[str]:
    """Prefer paragraph/bullet boundaries before sentence-level split."""
    paragraphs = [p.strip() for p in re.split(r"\n{2,}", text) if p.strip()]
    units: list[str] = []
    for paragraph in paragraphs:
        lines = [line.strip() for line in paragraph.split("\n") if line.strip()]
        if len(lines) == 1:
            line = lines[0]
            if _is_heading_line(line):
                units.append(_normalize_heading(line))
                continue

        heading: str | None = None
        added = 0
        for line in lines:
            if _is_heading_line(line):
                heading = _normalize_heading(line)
                continue
            if _is_bullet_line(line):
                bullet = _strip_bullet_prefix(line)
                units.append(_prefix_heading(heading, bullet))
                added += 1
                continue
            for sentence in _split_sentences(line):
                units.append(_prefix_heading(heading, sentence))
                added += 1

        if heading and added == 0:
            units.append(heading)
    return [u for u in units if len(u.split()) >= 3]


def _is_bullet_line(line: str) -> bool:
    return bool(re.match(r"^\s*(?:[-*]|[0-9]+[.)]|[A-Za-z][.)])\s+\S", line))


def _strip_bullet_prefix(line: str) -> str:
    return re.sub(r"^\s*(?:[-*]|[0-9]+[.)]|[A-Za-z][.)])\s+", "", line).strip()


def _is_heading_line(line: str) -> bool:
    stripped = line.strip()
    if not stripped:
        return False
    if stripped.endswith(":"):
        return True
    words = stripped.split()
    if len(words) <= 8 and stripped.isupper():
        return True
    lowered = stripped.lower()
    if len(words) <= 8 and re.match(r"^(bab|bagian|section|chapter)\b", lowered):
        return True
    return False


def _normalize_heading(line: str) -> str:
    return line.strip().rstrip(":").strip()


def _prefix_heading(heading: str | None, text: str) -> str:
    if heading:
        return f"{heading}: {text}"
    return text


def _split_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?;:])\s+", text.strip())
    return [part.strip() for part in parts if part.strip()]


def _split_oversized_unit(text: str, max_words: int = 220) -> list[str]:
    sentences = _split_sentences(text)
    if not sentences:
        return [text]

    out: list[str] = []
    current: list[str] = []
    words = 0
    for sentence in sentences:
        sent_words = sentence.split()
        if current and words + len(sent_words) > max_words:
            out.append(" ".join(current).strip())
            current = [sentence]
            words = len(sent_words)
        else:
            current.append(sentence)
            words += len(sent_words)
    if current:
        out.append(" ".join(current).strip())
    return out


def _deduplicate_chunks(chunks: list[Chunk]) -> list[Chunk]:
    deduped: list[Chunk] = []
    seen: set[str] = set()
    for chunk in chunks:
        key = re.sub(r"\s+", " ", chunk.content.strip().lower())
        if not key or key in seen:
            continue
        seen.add(key)
        deduped.append(Chunk(index=len(deduped), content=chunk.content))
    return deduped
