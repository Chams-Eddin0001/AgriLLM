"""Audio transcription proxy router (delegates to isolated faster-whisper service)."""

from __future__ import annotations

import os
from typing import Optional

import httpx
from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, UploadFile

from agrillm.webapi.chat import get_current_user_id_optional
from agrillm.webapi.security import client_ip, rate_limiter

router = APIRouter(prefix="/api", tags=["audio"])

MAX_AUDIO_BYTES = 15 * 1024 * 1024  # 15 MB


@router.post("/audio/transcribe")
async def transcribe_audio(
    request: Request,
    file: UploadFile = File(...),
    lang: Optional[str] = Form(None),
    user_id: str = Depends(get_current_user_id_optional),
):
    rate_limiter.check(f"audio:{client_ip(request)}", limit=20, window_seconds=60)
    raw = await file.read()
    if not raw or len(raw) > MAX_AUDIO_BYTES:
        raise HTTPException(status_code=422, detail="Audio must be between 1 byte and 15 MB.")

    stt_url = os.environ.get("AGRILLM_STT_URL", "http://127.0.0.1:8002").rstrip("/")
    try:
        async with httpx.AsyncClient(timeout=45.0) as client:
            resp = await client.post(
                f"{stt_url}/transcribe",
                files={"file": (file.filename or "audio.webm", raw, file.content_type or "audio/webm")},
                data={"lang": lang or "auto"},
            )
        if resp.status_code != 200:
            raise HTTPException(status_code=502, detail=f"STT service error: {resp.text}")
        return resp.json()
    except httpx.HTTPError as exc:
        raise HTTPException(
            status_code=503,
            detail=(
                "Local STT service is not running. Start scripts/stt_service.py on port 8002 "
                "or enable the browser Web Speech API fast path."
            ),
        ) from exc
