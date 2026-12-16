"""Photo diagnosis (EXIF-stripped) and document RAG upload (PDF/DOCX/TXT/CSV/XLSX) router."""

from __future__ import annotations

import base64
import csv
import io
import json
import os
import uuid
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import numpy as np
from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, Request, UploadFile
from PIL import Image, ImageOps

from agrillm.webapi.chat import get_current_user_id_optional
from agrillm.webapi.db import get_conn
from agrillm.webapi.security import client_ip, rate_limiter

router = APIRouter(prefix="/api", tags=["uploads"])

MAX_IMAGE_BYTES = 4 * 1024 * 1024   # 4 MB
MAX_DOC_BYTES = 10 * 1024 * 1024    # 10 MB


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _user_upload_dir(user_id: str) -> Path:
    base = Path(os.environ.get("AGRILLM_USER_DATA_DIR", "data/user"))
    d = base / user_id / "uploads"
    d.mkdir(parents=True, exist_ok=True)
    return d


def detect_image_mime(data: bytes) -> Optional[str]:
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    return None


def strip_exif_and_reencode(data: bytes, mime: str) -> bytes:
    """Decode image, apply orientation, and re-encode without any EXIF/GPS metadata."""
    img = Image.open(io.BytesIO(data))
    img = ImageOps.exif_transpose(img)
    clean = Image.new(img.mode if img.mode in ("RGB", "RGBA", "L") else "RGB", img.size)
    if clean.mode != img.mode:
        img = img.convert(clean.mode)
    clean.putdata(list(img.getdata()))
    out = io.BytesIO()
    fmt = "JPEG" if mime == "image/jpeg" else ("PNG" if mime == "image/png" else "WEBP")
    if fmt == "JPEG" and clean.mode == "RGBA":
        clean = clean.convert("RGB")
    clean.save(out, format=fmt, quality=90)
    return out.getvalue()


def detect_doc_kind(data: bytes, filename: str) -> str:
    """Validate document type using magic bytes / zip structure + extension."""
    ext = Path(filename or "").suffix.lower()
    if data.startswith(b"%PDF-"):
        return "pdf"
    if data.startswith(b"PK\x03\x04"):
        try:
            with zipfile.ZipFile(io.BytesIO(data)) as zf:
                names = set(zf.namelist())
                if "word/document.xml" in names:
                    return "docx"
                if "xl/workbook.xml" in names:
                    return "xlsx"
        except zipfile.BadZipFile:
            raise HTTPException(status_code=422, detail="Corrupted Office archive.")
        raise HTTPException(status_code=422, detail="Unsupported ZIP archive; expected DOCX or XLSX.")
    # Plain text / CSV: reject binary null bytes
    if b"\x00" in data[:4096]:
        raise HTTPException(status_code=422, detail="Unsupported binary file format.")
    if ext == ".csv":
        return "csv"
    if ext in (".txt", ".md", ".log", ""):
        return "txt"
    raise HTTPException(status_code=422, detail="Unsupported file type. Allowed: PDF, DOCX, TXT, CSV, XLSX.")


def extract_document_text(data: bytes, kind: str) -> str:
    if kind == "txt":
        return data.decode("utf-8", errors="replace")
    if kind == "csv":
        text = data.decode("utf-8", errors="replace")
        rows = list(csv.reader(io.StringIO(text)))
        return "\n".join(" | ".join(cell.strip() for cell in row) for row in rows if any(row))
    if kind == "pdf":
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(data))
        pages = [page.extract_text() or "" for page in reader.pages[:80]]
        return "\n\n".join(p.strip() for p in pages if p.strip())
    if kind == "docx":
        from docx import Document

        doc = Document(io.BytesIO(data))
        parts = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
        for table in doc.tables:
            for row in table.rows:
                cells = [c.text.strip() for c in row.cells if c.text.strip()]
                if cells:
                    parts.append(" | ".join(cells))
        return "\n".join(parts)
    if kind == "xlsx":
        import openpyxl

        wb = openpyxl.load_workbook(io.BytesIO(data), read_only=True, data_only=True)
        lines: list[str] = []
        for sheet in wb.sheetnames[:10]:
            ws = wb[sheet]
            lines.append(f"[Sheet: {sheet}]")
            for row in ws.iter_rows(max_row=500, values_only=True):
                vals = [str(v).strip() for v in row if v is not None and str(v).strip()]
                if vals:
                    lines.append(" | ".join(vals))
        return "\n".join(lines)
    return ""


def chunk_text(text: str, chunk_size: int = 500, overlap: int = 80) -> list[str]:
    cleaned = "\n".join(line.strip() for line in text.splitlines() if line.strip())
    if not cleaned:
        return []
    chunks: list[str] = []
    start = 0
    while start < len(cleaned):
        end = min(len(cleaned), start + chunk_size)
        chunks.append(cleaned[start:end])
        if end >= len(cleaned):
            break
        start = max(start + 1, end - overlap)
    return chunks[:200]


def embed_texts(texts: list[str], gen: Any, is_query: bool = False) -> np.ndarray:
    """Reuse existing Retriever's SentenceTransformer if loaded; otherwise lightweight deterministic projection."""
    retriever = getattr(gen, "retriever", None) if gen is not None else None
    model = getattr(retriever, "model", None) if retriever is not None else None
    prefix = "query: " if is_query else "passage: "
    if model is not None:
        vecs = model.encode([prefix + t for t in texts], normalize_embeddings=True)
        return np.asarray(vecs, dtype=np.float32)

    # Lightweight deterministic fallback (no extra model loaded in RAM)
    dim = 128
    out = np.zeros((len(texts), dim), dtype=np.float32)
    for i, t in enumerate(texts):
        for ch in t.lower():
            out[i, ord(ch) % dim] += 1.0
        norm = float(np.linalg.norm(out[i]))
        if norm > 0:
            out[i] /= norm
    return out


def search_user_doc_chunks(
    user_id: str,
    query: str,
    gen: Any,
    conversation_id: Optional[str] = None,
    k: int = 3,
) -> list[dict[str, str]]:
    with get_conn() as conn:
        if conversation_id:
            rows = conn.execute(
                """
                SELECT dc.text, dc.embedding_blob, d.filename
                FROM doc_chunks dc
                JOIN documents d ON d.id = dc.document_id
                WHERE dc.user_id = ? AND (dc.conversation_id = ? OR dc.conversation_id IS NULL)
                ORDER BY dc.chunk_index ASC
                LIMIT 400
                """,
                (user_id, conversation_id),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT dc.text, dc.embedding_blob, d.filename
                FROM doc_chunks dc
                JOIN documents d ON d.id = dc.document_id
                WHERE dc.user_id = ?
                ORDER BY dc.chunk_index ASC
                LIMIT 400
                """,
                (user_id,),
            ).fetchall()
    if not rows:
        return []

    q_vec = embed_texts([query], gen, is_query=True)[0]
    scored: list[tuple[float, str, str]] = []
    for r in rows:
        vec = np.frombuffer(r["embedding_blob"], dtype=np.float32)
        if vec.shape[0] != q_vec.shape[0]:
            continue
        score = float(np.dot(vec, q_vec))
        scored.append((score, r["filename"], r["text"]))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [{"filename": fn, "snippet": txt} for _, fn, txt in scored[:k]]


@router.post("/uploads/photo")
async def upload_photo_and_diagnose(
    request: Request,
    file: UploadFile = File(...),
    crop: Optional[str] = Form(None),
    lang: Optional[str] = Form("ar"),
    conversation_id: Optional[str] = Form(None),
    user_id: str = Depends(get_current_user_id_optional),
):
    rate_limiter.check(f"upload:{client_ip(request)}", limit=30, window_seconds=60)
    raw = await file.read()
    if not raw or len(raw) > MAX_IMAGE_BYTES:
        raise HTTPException(status_code=422, detail="Photo must be between 1 byte and 4 MB.")
    mime = detect_image_mime(raw)
    if not mime:
        raise HTTPException(status_code=422, detail="Unsupported photo format. Use JPEG, PNG, or WebP.")

    try:
        clean_bytes = strip_exif_and_reencode(raw, mime)
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Invalid image file: {exc}") from exc

    att_id = str(uuid.uuid4())
    ext = "jpg" if mime == "image/jpeg" else ("png" if mime == "image/png" else "webp")
    dest = _user_upload_dir(user_id) / f"{att_id}.{ext}"
    dest.write_bytes(clean_bytes)

    gen = getattr(request.app.state, "gen", None)
    diagnosis: dict[str, Any]
    if gen is not None and hasattr(gen, "diagnose") and getattr(gen, "vision_enabled", False):
        clean_b64 = base64.b64encode(clean_bytes).decode("ascii")
        try:
            diagnosis = gen.diagnose(
                image_base64=clean_b64,
                mime_type=mime,
                crop=crop,
                lang=lang,
            )
        except Exception as exc:
            diagnosis = {
                "is_plant": True,
                "crop": crop,
                "likely_disease": None,
                "confidence": 0.0,
                "visible_signs": [],
                "candidates": [],
                "diagnosis_status": "uncertain",
                "symptoms": [],
                "cure": {"organic": [], "chemical": [], "prevention": []},
                "needs_better_photo": True,
                "disclaimer": f"Vision diagnosis unavailable: {exc}",
            }
    else:
        diagnosis = {
            "is_plant": True,
            "crop": crop,
            "likely_disease": None,
            "confidence": 0.0,
            "visible_signs": [],
            "candidates": [],
            "diagnosis_status": "uncertain",
            "symptoms": [],
            "cure": {"organic": [], "chemical": [], "prevention": []},
            "needs_better_photo": True,
            "disclaimer": "Vision model not loaded on server. Photo saved securely with EXIF stripped.",
        }

    with get_conn() as conn:
        conn.execute(
            """
            INSERT INTO attachments (id, user_id, conversation_id, kind, filename, mime_type, size_bytes, storage_path, analysis_json, created_at)
            VALUES (?, ?, ?, 'photo', ?, ?, ?, ?, ?, ?)
            """,
            (
                att_id,
                user_id,
                conversation_id,
                (file.filename or f"photo.{ext}")[:120],
                mime,
                len(clean_bytes),
                str(dest),
                json.dumps(diagnosis, ensure_ascii=False),
                _now_iso(),
            ),
        )

    return {"attachment_id": att_id, "mime_type": mime, "size_bytes": len(clean_bytes), "diagnosis": diagnosis}


@router.post("/uploads/file")
async def upload_document(
    request: Request,
    file: UploadFile = File(...),
    conversation_id: Optional[str] = Form(None),
    user_id: str = Depends(get_current_user_id_optional),
):
    rate_limiter.check(f"upload:{client_ip(request)}", limit=30, window_seconds=60)
    raw = await file.read()
    if not raw or len(raw) > MAX_DOC_BYTES:
        raise HTTPException(status_code=422, detail="File must be between 1 byte and 10 MB.")

    filename = (file.filename or "document.txt")[:160]
    kind = detect_doc_kind(raw, filename)
    text = extract_document_text(raw, kind)
    chunks = chunk_text(text)
    if not chunks:
        raise HTTPException(status_code=422, detail="Could not extract readable text from file.")

    gen = getattr(request.app.state, "gen", None)
    vecs = embed_texts(chunks, gen, is_query=False)
    doc_id = str(uuid.uuid4())
    now = _now_iso()

    with get_conn() as conn:
        conn.execute(
            """
            INSERT INTO documents (id, user_id, conversation_id, filename, mime_type, size_bytes, chunk_count, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (doc_id, user_id, conversation_id, filename, kind, len(raw), len(chunks), now),
        )
        for idx, (chunk_str, vec) in enumerate(zip(chunks, vecs)):
            conn.execute(
                """
                INSERT INTO doc_chunks (id, document_id, user_id, conversation_id, chunk_index, text, embedding_blob)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (str(uuid.uuid4()), doc_id, user_id, conversation_id, idx, chunk_str, vec.astype(np.float32).tobytes()),
            )

    return {"document_id": doc_id, "filename": filename, "kind": kind, "chunk_count": len(chunks)}


@router.get("/documents")
def list_documents(
    conversation_id: Optional[str] = Query(None),
    user_id: str = Depends(get_current_user_id_optional),
):
    with get_conn() as conn:
        if conversation_id:
            rows = conn.execute(
                "SELECT id, filename, mime_type, size_bytes, chunk_count, created_at FROM documents "
                "WHERE user_id = ? AND (conversation_id = ? OR conversation_id IS NULL) ORDER BY created_at DESC",
                (user_id, conversation_id),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT id, filename, mime_type, size_bytes, chunk_count, created_at FROM documents "
                "WHERE user_id = ? ORDER BY created_at DESC",
                (user_id,),
            ).fetchall()
    return {"documents": [dict(r) for r in rows]}


@router.delete("/documents/{document_id}")
def delete_document(
    document_id: str,
    user_id: str = Depends(get_current_user_id_optional),
):
    with get_conn() as conn:
        cur = conn.execute("DELETE FROM documents WHERE id = ? AND user_id = ?", (document_id, user_id))
        if cur.rowcount == 0:
            raise HTTPException(status_code=404, detail="Document not found")
    return {"deleted": True, "id": document_id}
