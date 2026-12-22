"""Hardened upload security & RAG/vision ingestion (ONLY PDF, DOCX, and JPEG/PNG/WebP photos)."""

from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import re
import subprocess
import sys
import uuid
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import defusedxml.ElementTree as ET
import numpy as np
import pikepdf
from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, Request, Response, UploadFile
from PIL import Image, ImageOps

from agrillm.webapi.chat import get_current_user_id_optional
from agrillm.webapi.db import get_conn
from agrillm.webapi.security import client_ip, rate_limiter
from agrillm.webapi.supabase_client import (
    is_supabase_configured,
    log_audit_event,
    rest_delete,
    rest_insert,
    rest_select,
    storage_create_signed_url,
    storage_upload,
)

router = APIRouter(prefix="/api", tags=["uploads"])

MAX_IMAGE_BYTES = 8 * 1024 * 1024   # 8 MB
MAX_DOC_BYTES = 10 * 1024 * 1024    # 10 MB
MAX_IMAGE_PIXELS = 25_000_000       # 25 MP decompression-bomb guard
MAX_PDF_PAGES = 80
MAX_ZIP_ENTRIES = 200
MAX_ZIP_UNCOMPRESSED = 50 * 1024 * 1024
MAX_ZIP_RATIO = 50.0
USER_QUOTA_FILES = 100

ALLOWED_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}
ALLOWED_IMAGE_MIMES = {"image/jpeg", "image/png", "image/webp"}
ALLOWED_DOC_EXTS = {".pdf", ".docx"}
ALLOWED_DOC_MIMES = {
    "pdf": {"application/pdf"},
    "docx": {"application/vnd.openxmlformats-officedocument.wordprocessingml.document"},
}
FORBIDDEN_PDF_TOKENS = (b"/JavaScript", b"/JS", b"/Launch", b"/EmbeddedFile", b"/RichMedia", b"/XFA")


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sanitize_display_name(filename: Optional[str], fallback: str) -> str:
    base = Path(filename or fallback).name
    cleaned = re.sub(r"[^A-Za-z0-9._\-\u0600-\u06FF ]+", "_", base).strip()
    return (cleaned or fallback)[:120]


def _user_upload_dir(user_id: str) -> Path:
    base = Path(os.environ.get("AGRILLM_USER_DATA_DIR", "data/user"))
    d = base / user_id / "uploads"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _reject(user_id: str, reason: str, kind: str) -> HTTPException:
    log_audit_event(user_id if user_id != "local-default" else None, "upload_rejected", {"kind": kind, "reason": reason[:120]})
    return HTTPException(status_code=422, detail=reason)


def _scan_clamav_if_enabled(data: bytes, user_id: str) -> None:
    if os.environ.get("AGRILLM_CLAMAV_ENABLED", "0") != "1":
        return
    try:
        import clamd

        host = os.environ.get("AGRILLM_CLAMAV_HOST", "127.0.0.1")
        port = int(os.environ.get("AGRILLM_CLAMAV_PORT", "3310"))
        cd = clamd.ClamdNetworkSocket(host=host, port=port, timeout=10)
        res = cd.instream(io.BytesIO(data))
        status = res.get("stream", ("OK",))[0] if isinstance(res, dict) else "OK"
        if status != "OK":
            raise _reject(user_id, "Upload failed malware scan.", "clamav")
    except HTTPException:
        raise
    except Exception as exc:
        raise _reject(user_id, f"Malware scanner unavailable: {exc}", "clamav") from exc


def detect_image_mime(data: bytes) -> Optional[str]:
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    return None


def validate_and_reencode_image(raw: bytes, filename: Optional[str], declared_mime: Optional[str], user_id: str) -> tuple[bytes, str]:
    ext = Path(filename or "").suffix.lower()
    if ext and ext not in ALLOWED_IMAGE_EXTS:
        raise _reject(user_id, "Unsupported image extension. Allowed: .jpg, .jpeg, .png, .webp.", "photo")

    magic_mime = detect_image_mime(raw)
    if not magic_mime:
        raise _reject(user_id, "Invalid image magic bytes. Only JPEG, PNG, and WebP are allowed.", "photo")

    if declared_mime:
        dm = declared_mime.split(";")[0].strip().lower()
        if dm == "image/jpg":
            dm = "image/jpeg"
        if dm not in ALLOWED_IMAGE_MIMES or dm != magic_mime:
            raise _reject(user_id, "Declared image MIME type does not match file content.", "photo")

    ext_to_mime = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png", ".webp": "image/webp"}
    if ext in ext_to_mime and ext_to_mime[ext] != magic_mime:
        raise _reject(user_id, "Image file extension does not match actual image format.", "photo")

    prev_max = Image.MAX_IMAGE_PIXELS
    Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS
    try:
        img = Image.open(io.BytesIO(raw))
        img.verify()
        img = Image.open(io.BytesIO(raw))
        w, h = img.size
        if w <= 0 or h <= 0 or (w * h) > MAX_IMAGE_PIXELS:
            raise _reject(user_id, "Image pixel dimensions exceed safety limit.", "photo")
        if getattr(img, "is_animated", False) or getattr(img, "n_frames", 1) > 1:
            raise _reject(user_id, "Animated images are not allowed.", "photo")
        img = ImageOps.exif_transpose(img)
        target_mode = "RGBA" if (magic_mime == "image/png" and img.mode in ("RGBA", "LA")) else "RGB"
        if img.mode != target_mode:
            img = img.convert(target_mode)
        clean = Image.new(target_mode, img.size)
        clean.putdata(list(img.getdata()))
        out = io.BytesIO()
        fmt = "JPEG" if magic_mime == "image/jpeg" else ("PNG" if magic_mime == "image/png" else "WEBP")
        clean.save(out, format=fmt, quality=90)
        return out.getvalue(), magic_mime
    except HTTPException:
        raise
    except Image.DecompressionBombError as exc:
        raise _reject(user_id, "Image rejected as potential decompression bomb.", "photo") from exc
    except Exception as exc:
        raise _reject(user_id, f"Corrupt or unsupported image: {exc}", "photo") from exc
    finally:
        Image.MAX_IMAGE_PIXELS = prev_max


def validate_pdf_bytes(data: bytes, user_id: str) -> None:
    if not data.startswith(b"%PDF-"):
        raise _reject(user_id, "Invalid PDF magic bytes.", "pdf")
    for tok in FORBIDDEN_PDF_TOKENS:
        if tok in data:
            raise _reject(user_id, f"PDF contains forbidden active content ({tok.decode('ascii', 'ignore')}).", "pdf")
    try:
        with pikepdf.open(io.BytesIO(data)) as pdf:
            if pdf.is_encrypted:
                raise _reject(user_id, "Encrypted PDFs are not allowed.", "pdf")
            if len(pdf.pages) > MAX_PDF_PAGES:
                raise _reject(user_id, f"PDF exceeds maximum page limit ({MAX_PDF_PAGES}).", "pdf")
            root = pdf.Root
            if "/Names" in root and "/JavaScript" in root["/Names"]:
                raise _reject(user_id, "PDF contains JavaScript.", "pdf")
            if "/Names" in root and "/EmbeddedFiles" in root["/Names"]:
                raise _reject(user_id, "PDF contains embedded files.", "pdf")
            if "/AcroForm" in root and "/XFA" in root["/AcroForm"]:
                raise _reject(user_id, "PDF contains XFA forms.", "pdf")
            if "/OpenAction" in root:
                raise _reject(user_id, "PDF contains forbidden OpenAction trigger.", "pdf")
    except HTTPException:
        raise
    except pikepdf.PasswordError as exc:
        raise _reject(user_id, "Encrypted PDFs are not allowed.", "pdf") from exc
    except Exception as exc:
        raise _reject(user_id, f"Invalid or malformed PDF: {exc}", "pdf") from exc


def validate_docx_bytes(data: bytes, user_id: str) -> None:
    if not data.startswith(b"PK\x03\x04"):
        raise _reject(user_id, "Invalid DOCX archive header.", "docx")
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as zf:
            infos = zf.infolist()
            if len(infos) > MAX_ZIP_ENTRIES:
                raise _reject(user_id, "DOCX archive exceeds maximum entry count.", "docx")
            total_uncompressed = 0
            names: set[str] = set()
            for info in infos:
                name = info.filename
                if name.startswith("/") or ".." in Path(name).parts:
                    raise _reject(user_id, "DOCX archive contains unsafe path traversal.", "docx")
                names.add(name)
                low = name.lower()
                if "vbaproject.bin" in low or "oleobject" in low or low.startswith("word/embeddings/"):
                    raise _reject(user_id, "DOCX contains forbidden macros or embedded objects.", "docx")
                total_uncompressed += info.file_size
                if total_uncompressed > MAX_ZIP_UNCOMPRESSED:
                    raise _reject(user_id, "DOCX exceeds uncompressed size limit (zip bomb guard).", "docx")
                if info.compress_size > 0 and (info.file_size / info.compress_size) > MAX_ZIP_RATIO:
                    raise _reject(user_id, "DOCX compression ratio exceeds safety limit (zip bomb guard).", "docx")

            if "word/document.xml" not in names:
                raise _reject(user_id, "Invalid DOCX: missing word/document.xml.", "docx")

            # Check relationships for TargetMode="External"
            for name in names:
                if name.endswith(".rels"):
                    rel_bytes = zf.read(name)
                    root = ET.fromstring(rel_bytes)
                    for elem in root.iter():
                        if elem.attrib.get("TargetMode", "").lower() == "external":
                            raise _reject(user_id, "DOCX contains forbidden external relationship.", "docx")
    except HTTPException:
        raise
    except zipfile.BadZipFile as exc:
        raise _reject(user_id, "Corrupted DOCX archive.", "docx") from exc
    except Exception as exc:
        raise _reject(user_id, f"Invalid DOCX XML/archive: {exc}", "docx") from exc


def extract_text_isolated(data: bytes, kind: str, user_id: str) -> str:
    """Run text extraction in an isolated subprocess with timeout and memory limits."""
    worker = Path(__file__).with_name("doc_extract_worker.py")
    proc = subprocess.run(
        [sys.executable, str(worker), kind],
        input=data,
        capture_output=True,
        timeout=15,
        check=False,
    )
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", errors="replace")[:200]
        raise _reject(user_id, f"Document text extraction failed: {err}", kind)
    return proc.stdout.decode("utf-8", errors="replace").strip()


def detect_doc_kind(data: bytes, filename: Optional[str], declared_mime: Optional[str], user_id: str) -> str:
    ext = Path(filename or "").suffix.lower()
    if ext not in ALLOWED_DOC_EXTS:
        raise _reject(user_id, "Unsupported file extension. Only .pdf and .docx documents are allowed.", "doc")

    kind = "pdf" if ext == ".pdf" else "docx"
    if declared_mime:
        dm = declared_mime.split(";")[0].strip().lower()
        if dm not in ALLOWED_DOC_MIMES[kind] and dm != "application/octet-stream":
            raise _reject(user_id, "Declared MIME type does not match document extension.", kind)

    if kind == "pdf":
        validate_pdf_bytes(data, user_id)
    else:
        validate_docx_bytes(data, user_id)
    return kind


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
    retriever = getattr(gen, "retriever", None) if gen is not None else None
    model = getattr(retriever, "model", None) if retriever is not None else None
    prefix = "query: " if is_query else "passage: "
    if model is not None:
        vecs = model.encode([prefix + t for t in texts], normalize_embeddings=True)
        return np.asarray(vecs, dtype=np.float32)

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


def _check_user_quota(user_id: str) -> None:
    if is_supabase_configured():
        rows = rest_select("attachments", {"user_id": f"eq.{user_id}", "select": "id"}) or []
        if len(rows) >= USER_QUOTA_FILES:
            raise HTTPException(status_code=429, detail="Upload quota exceeded.")
        return
    with get_conn() as conn:
        cnt = conn.execute("SELECT COUNT(*) FROM attachments WHERE user_id = ?", (user_id,)).fetchone()[0]
        if cnt >= USER_QUOTA_FILES:
            raise HTTPException(status_code=429, detail="Upload quota exceeded.")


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
    _check_user_quota(user_id)
    raw = await file.read()
    if not raw or len(raw) > MAX_IMAGE_BYTES:
        raise _reject(user_id, "Photo must be between 1 byte and 8 MB.", "photo")

    _scan_clamav_if_enabled(raw, user_id)
    clean_bytes, mime = validate_and_reencode_image(raw, file.filename, file.content_type, user_id)

    att_id = str(uuid.uuid4())
    ext = "jpg" if mime == "image/jpeg" else ("png" if mime == "image/png" else "webp")
    storage_rel = f"{user_id}/{att_id}.{ext}"
    sha256_hex = hashlib.sha256(clean_bytes).hexdigest()
    display_name = _sanitize_display_name(file.filename, f"photo.{ext}")

    if is_supabase_configured():
        storage_upload("user-uploads", storage_rel, clean_bytes, mime)
    else:
        dest = _user_upload_dir(user_id) / f"{att_id}.{ext}"
        dest.write_bytes(clean_bytes)
        storage_rel = str(dest)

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
                "engine": "unavailable",
                "top_probabilities": [],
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
            "engine": "unavailable",
            "top_probabilities": [],
        }

    if is_supabase_configured():
        rest_insert(
            "attachments",
            {
                "id": att_id,
                "user_id": user_id,
                "conversation_id": conversation_id,
                "storage_path": storage_rel,
                "kind": "photo",
                "size": len(clean_bytes),
                "sha256": sha256_hex,
                "status": "clean",
                "created_at": _now_iso(),
            },
        )
    else:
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
                    display_name,
                    mime,
                    len(clean_bytes),
                    storage_rel,
                    json.dumps(diagnosis, ensure_ascii=False),
                    _now_iso(),
                ),
            )

    return {
        "attachment_id": att_id,
        "mime_type": mime,
        "size_bytes": len(clean_bytes),
        "sha256": sha256_hex,
        "diagnosis": diagnosis,
    }


@router.post("/uploads/file")
async def upload_document(
    request: Request,
    file: UploadFile = File(...),
    conversation_id: Optional[str] = Form(None),
    user_id: str = Depends(get_current_user_id_optional),
):
    rate_limiter.check(f"upload:{client_ip(request)}", limit=30, window_seconds=60)
    _check_user_quota(user_id)
    raw = await file.read()
    if not raw or len(raw) > MAX_DOC_BYTES:
        raise _reject(user_id, "Document must be between 1 byte and 10 MB.", "doc")

    _scan_clamav_if_enabled(raw, user_id)
    display_name = _sanitize_display_name(file.filename, "document.pdf")
    kind = detect_doc_kind(raw, display_name, file.content_type, user_id)
    text = extract_text_isolated(raw, kind, user_id)
    from agrillm.webapi.scope_guard import check_input_scope

    doc_allowed, doc_reason = check_input_scope(text[:2500])
    if not doc_allowed and doc_reason in ("harmful_dual_use", "jailbreak"):
        raise _reject(user_id, f"Document rejected by scope/safety guard ({doc_reason}).", kind)

    chunks = chunk_text(text)
    if not chunks:
        raise _reject(user_id, "Could not extract readable text from document.", kind)

    gen = getattr(request.app.state, "gen", None)
    vecs = embed_texts(chunks, gen, is_query=False)
    doc_id = str(uuid.uuid4())
    sha256_hex = hashlib.sha256(raw).hexdigest()
    now = _now_iso()
    storage_rel = f"{user_id}/{doc_id}.{kind}"

    if is_supabase_configured():
        mime = "application/pdf" if kind == "pdf" else "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
        storage_upload("user-uploads", storage_rel, raw, mime)
        rest_insert(
            "attachments",
            {
                "id": doc_id,
                "user_id": user_id,
                "conversation_id": conversation_id,
                "storage_path": storage_rel,
                "kind": kind,
                "size": len(raw),
                "sha256": sha256_hex,
                "status": "clean",
                "created_at": now,
            },
        )

    with get_conn() as conn:
        conn.execute(
            """
            INSERT INTO documents (id, user_id, conversation_id, filename, mime_type, size_bytes, chunk_count, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (doc_id, user_id, conversation_id, display_name, kind, len(raw), len(chunks), now),
        )
        for idx, (chunk_str, vec) in enumerate(zip(chunks, vecs)):
            conn.execute(
                """
                INSERT INTO doc_chunks (id, document_id, user_id, conversation_id, chunk_index, text, embedding_blob)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (str(uuid.uuid4()), doc_id, user_id, conversation_id, idx, chunk_str, vec.astype(np.float32).tobytes()),
            )

    return {
        "document_id": doc_id,
        "filename": display_name,
        "kind": kind,
        "chunk_count": len(chunks),
        "sha256": sha256_hex,
    }


@router.get("/uploads/{attachment_id}/signed-url")
def get_attachment_signed_url(
    attachment_id: str,
    user_id: str = Depends(get_current_user_id_optional),
):
    if is_supabase_configured():
        att = rest_select(
            "attachments",
            {"id": f"eq.{attachment_id}", "user_id": f"eq.{user_id}", "select": "storage_path"},
            single=True,
        )
        if not att:
            raise HTTPException(status_code=404, detail="Attachment not found")
        signed = storage_create_signed_url("user-uploads", att["storage_path"], expires_in=120)
        return {"signed_url": signed, "expires_in": 120}

    with get_conn() as conn:
        row = conn.execute(
            "SELECT storage_path, mime_type, filename FROM attachments WHERE id = ? AND user_id = ?",
            (attachment_id, user_id),
        ).fetchone()
    if not row or not Path(row["storage_path"]).exists():
        raise HTTPException(status_code=404, detail="Attachment not found")
    return Response(
        content=Path(row["storage_path"]).read_bytes(),
        media_type=row["mime_type"],
        headers={
            "Content-Disposition": f'attachment; filename="{_sanitize_display_name(row["filename"], "file")}"',
            "X-Content-Type-Options": "nosniff",
        },
    )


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
    if is_supabase_configured():
        rest_delete("attachments", {"id": f"eq.{document_id}", "user_id": f"eq.{user_id}"})
    with get_conn() as conn:
        cur = conn.execute("DELETE FROM documents WHERE id = ? AND user_id = ?", (document_id, user_id))
        if cur.rowcount == 0:
            raise HTTPException(status_code=404, detail="Document not found")
    return {"deleted": True, "id": document_id}
