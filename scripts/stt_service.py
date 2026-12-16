"""
Standalone optional local Speech-to-Text (STT) microservice using faster-whisper.

Intended to run in an isolated Python 3.12/3.13 venv (since ctranslate2 may lack
Python 3.14 wheels) so the main AgriLLM .venv stays untouched.

Lazy-loads the Whisper model on first transcription request and unloads it after
IDLE_UNLOAD_SECONDS (default 120s) to conserve system RAM.

Run:
    python3.12 -m venv .venv-stt && .venv-stt/bin/pip install fastapi uvicorn python-multipart faster-whisper
    .venv-stt/bin/uvicorn scripts.stt_service:app --host 127.0.0.1 --port 8002
"""

from __future__ import annotations

import gc
import os
import tempfile
import threading
import time
from typing import Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile

MODEL_SIZE = os.environ.get("AGRILLM_STT_MODEL", "base")
IDLE_UNLOAD_SECONDS = int(os.environ.get("AGRILLM_STT_IDLE_SECONDS", "120"))

app = FastAPI(title="AgriLLM Local STT Service")

_lock = threading.Lock()
_model = None
_last_used = 0.0


def _get_model():
    global _model, _last_used
    if _model is None:
        from faster_whisper import WhisperModel

        _model = WhisperModel(MODEL_SIZE, device="cpu", compute_type="int8")
    _last_used = time.monotonic()
    return _model


def _unload_watcher() -> None:
    global _model
    while True:
        time.sleep(30)
        with _lock:
            if _model is not None and (time.monotonic() - _last_used) > IDLE_UNLOAD_SECONDS:
                _model = None
                gc.collect()


threading.Thread(target=_unload_watcher, daemon=True).start()


@app.get("/health")
def health():
    return {"status": "ok", "model": MODEL_SIZE, "loaded": _model is not None}


@app.post("/transcribe")
async def transcribe(
    file: UploadFile = File(...),
    lang: Optional[str] = Form(None),
):
    raw = await file.read()
    if not raw or len(raw) > 15 * 1024 * 1024:
        raise HTTPException(status_code=422, detail="Audio must be between 1 byte and 15 MB.")

    language = None if not lang or lang == "auto" else ("ar" if lang == "tn" else lang)
    with tempfile.NamedTemporaryFile(suffix=".webm", delete=True) as tmp:
        tmp.write(raw)
        tmp.flush()
        with _lock:
            model = _get_model()
            segments, info = model.transcribe(tmp.name, language=language, beam_size=1)
            text = " ".join(seg.text.strip() for seg in segments if seg.text.strip())
    return {
        "text": text,
        "language": getattr(info, "language", language or "unknown"),
        "note": "Tunisian Derja recognition may have reduced accuracy; Standard Arabic/French/English are stronger.",
    }
