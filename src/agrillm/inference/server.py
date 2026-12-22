"""
AgriLLM HTTP server (FastAPI) — the bridge AgriConnect calls.

Run:
    # Recommended: fine-tuned LLM + RAG (see README "Fine-tuned LLM + RAG")
    #   export AGRILLM_BACKEND=llm AGRILLM_ADAPTER=checkpoints/llm/agri-gemma-v1
    # Legacy from-scratch model:
    export AGRILLM_CHECKPOINT=checkpoints/research/best.pt
    export AGRILLM_TOKENIZER_DIR=data/tokenizer      # optional
    export AGRILLM_DEVICE=cpu                         # optional
    export AGRILLM_API_KEY=some-long-random-secret    # strongly recommended
    uvicorn agrillm.inference.server:app --host 127.0.0.1 --port 8001

Endpoints:
    GET  /health
    POST /generate   (header: x-api-key, if AGRILLM_API_KEY is set)

Call it from AgriConnect SERVER code only (a Next.js route handler), never from the
browser, so the API key is not exposed. See docs/AGRICONNECT_INTEGRATION.md.
"""

from __future__ import annotations

import base64
import binascii
import hmac
import os
import re
from contextlib import asynccontextmanager
from typing import Any, Optional

from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

from agrillm.inference.generator import AgriGenerator

BACKEND = os.environ.get("AGRILLM_BACKEND", "scratch")  # "scratch" (old model) | "llm" (fine-tuned LLM + RAG)

DISCLAIMER = (
    "Experimental AI output. Not verified agronomic advice. Confirm pesticide, "
    "fertilizer and irrigation recommendations with a qualified agricultural engineer."
)


class GenerateRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=2000)
    lang: Optional[str] = Field(None, description="ar | tn | fr | en")
    max_new_tokens: int = Field(256 if BACKEND == "llm" else 100, ge=1, le=512)
    temperature: float = Field(0.3 if BACKEND == "llm" else 0.8, ge=0.0, le=2.0)
    top_k: Optional[int] = Field(40, ge=0, le=500)
    top_p: Optional[float] = Field(0.9 if BACKEND == "llm" else 0.95, gt=0.0, le=1.0)
    repetition_penalty: float = Field(1.05 if BACKEND == "llm" else 1.1, ge=1.0, le=2.0)
    seed: Optional[int] = None


class GenerateResponse(BaseModel):
    text: str
    prompt_tokens: int
    new_tokens: int
    stopped_by_eos: bool
    sources: list[dict] = []
    disclaimer: str = DISCLAIMER


MAX_IMAGE_BYTES = 4 * 1024 * 1024  # 4 MB
_DATA_URI_RE = re.compile(r"^data:image/(jpeg|jpg|png|webp);base64,(.+)$", re.IGNORECASE | re.DOTALL)


def _validate_image_base64(raw: str) -> tuple[str, str]:
    """Validate base64 image (jpeg/png/webp, max 4 MB decoded) and return (clean_b64, mime_type)."""
    s = raw.strip()
    m = _DATA_URI_RE.match(s)
    b64_part = m.group(2).strip() if m else s
    try:
        decoded = base64.b64decode(b64_part, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise HTTPException(status_code=422, detail=f"Invalid base64 image: {exc}") from exc

    if not decoded or len(decoded) > MAX_IMAGE_BYTES:
        raise HTTPException(status_code=422, detail="Image size must be between 1 byte and 4 MB")

    if decoded.startswith(b"\xff\xd8\xff"):
        mime = "image/jpeg"
    elif decoded.startswith(b"\x89PNG\r\n\x1a\n"):
        mime = "image/png"
    elif len(decoded) >= 12 and decoded[:4] == b"RIFF" and decoded[8:12] == b"WEBP":
        mime = "image/webp"
    else:
        raise HTTPException(status_code=422, detail="Unsupported image format. Use JPEG, PNG, or WebP.")

    return base64.b64encode(decoded).decode("ascii"), mime


class CureAdvice(BaseModel):
    organic: list[str] = []
    chemical: list[str] = []
    prevention: list[str] = []


class DiagnoseCandidate(BaseModel):
    disease_id: str = "unknown"
    display_name: str = "غير مؤكد"
    likelihood: str = "medium"
    matching_signs: str = ""
    probability: Optional[float] = None
    review_required: Optional[bool] = None


class DiagnoseRequest(BaseModel):
    image_base64: str = Field(..., min_length=16, max_length=6_000_000)
    crop: Optional[str] = Field(None, max_length=100)
    lang: Optional[str] = Field(None, description="ar | tn | tn | fr | en")


class DiagnoseResponse(BaseModel):
    is_plant: bool = True
    crop: Optional[str] = None
    likely_disease: Optional[str] = None
    confidence: float = Field(0.0, ge=0.0, le=1.0)
    visible_signs: list[str] = []
    candidates: list[DiagnoseCandidate] = []
    diagnosis_status: str = "uncertain"
    symptoms: list[str] = []
    cure: CureAdvice = Field(default_factory=CureAdvice)
    needs_better_photo: bool = False
    disclaimer: str = ""
    engine: str = "vlm"
    top_probabilities: list[dict[str, Any]] = []
    note: Optional[str] = None


def _check_key(x_api_key: Optional[str] = Header(default=None)) -> None:
    expected = os.environ.get("AGRILLM_API_KEY")
    if not expected:
        return  # auth disabled (local dev only)
    if not x_api_key or not hmac.compare_digest(x_api_key, expected):
        raise HTTPException(status_code=401, detail="Invalid or missing API key")


def create_app() -> FastAPI:
    state: dict[str, Any] = {"gen": None}

    @asynccontextmanager
    async def lifespan(fastapi_app: FastAPI):
        from agrillm.webapi.db import init_db

        init_db()
        ckpt = os.environ.get("AGRILLM_CHECKPOINT")
        if BACKEND == "llm":
            from agrillm.inference.llm_backend import LLMGenerator

            state["gen"] = LLMGenerator.load(
                adapter_dir=os.environ.get("AGRILLM_ADAPTER"),
                base_model=os.environ.get("AGRILLM_BASE_MODEL"),
                rag_dir=os.environ.get("AGRILLM_RAG_DIR", "data/rag"),
            )
        elif ckpt:
            state["gen"] = AgriGenerator.from_checkpoint(
                ckpt,
                tokenizer_dir=os.environ.get("AGRILLM_TOKENIZER_DIR", "data/tokenizer"),
                device=os.environ.get("AGRILLM_DEVICE", "cpu"),
            )
        fastapi_app.state.gen = state["gen"]
        market_task = None
        if os.environ.get("AGRILLM_ENABLE_MARKET_JOB") == "1":
            import asyncio
            from agrillm.webapi.market import run_market_scan

            async def _daily_market_loop():
                while True:
                    try:
                        await asyncio.to_thread(run_market_scan, state["gen"])
                    except Exception:
                        pass
                    await asyncio.sleep(86400)

            market_task = asyncio.create_task(_daily_market_loop())
        try:
            yield
        finally:
            if market_task is not None:
                market_task.cancel()

    app = FastAPI(title="AgriLLM", version="0.2.0", lifespan=lifespan)

    from fastapi.middleware.cors import CORSMiddleware
    from agrillm.webapi.audio import router as audio_router
    from agrillm.webapi.auth import router as auth_router
    from agrillm.webapi.chat import router as chat_router
    from agrillm.webapi.feedback import router as feedback_router
    from agrillm.webapi.market import router as market_router
    from agrillm.webapi.memory import router as memory_router
    from agrillm.webapi.uploads import router as uploads_router
    from agrillm.webapi.vision_engine import router as vision_engine_router

    cors_raw = os.environ.get("AGRILLM_CORS_ORIGINS", "http://127.0.0.1:3000,http://localhost:3000")
    cors_origins = [o.strip() for o in cors_raw.split(",") if o.strip()]
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cors_origins,
        allow_credentials=True,
        allow_methods=["GET", "POST", "PATCH", "DELETE", "OPTIONS"],
        allow_headers=["Content-Type", "x-csrf-token", "x-api-key"],
    )

    app.include_router(audio_router)
    app.include_router(auth_router)
    app.include_router(chat_router)
    app.include_router(feedback_router)
    app.include_router(market_router)
    app.include_router(memory_router)
    app.include_router(uploads_router)
    app.include_router(vision_engine_router)

    @app.get("/health")
    def health():
        gen = getattr(app.state, "gen", None) or state["gen"]
        return {
            "status": "ok",
            "model_loaded": gen is not None,
            "vision_enabled": bool(getattr(gen, "vision_enabled", False)),
        }

    @app.post("/generate", response_model=GenerateResponse, dependencies=[Depends(_check_key)])
    def generate(req: GenerateRequest):
        gen = getattr(app.state, "gen", None) or state["gen"]
        if gen is None:
            raise HTTPException(
                status_code=503,
                detail="No model loaded. Set AGRILLM_CHECKPOINT to a trained checkpoint.",
            )
        try:
            out = gen.generate(
                prompt=req.prompt,
                lang=req.lang,
                max_new_tokens=req.max_new_tokens,
                temperature=req.temperature,
                top_k=req.top_k,
                top_p=req.top_p,
                repetition_penalty=req.repetition_penalty,
                seed=req.seed,
            )
        except ValueError as e:
            raise HTTPException(status_code=422, detail=str(e))
        return GenerateResponse(**out)

    @app.post("/diagnose", response_model=DiagnoseResponse, dependencies=[Depends(_check_key)])
    def diagnose(req: DiagnoseRequest):
        gen = getattr(app.state, "gen", None) or state["gen"]
        if gen is None:
            raise HTTPException(
                status_code=503,
                detail="No model loaded. Set AGRILLM_GGUF_PATH or AGRILLM_CHECKPOINT.",
            )
        if not hasattr(gen, "diagnose") or not getattr(gen, "vision_enabled", False):
            raise HTTPException(
                status_code=503,
                detail="Vision projector (mmproj) not loaded. Set AGRILLM_MMPROJ_PATH or place checkpoints/mmproj-*.gguf.",
            )
        clean_b64, mime_type = _validate_image_base64(req.image_base64)
        try:
            out = gen.diagnose(
                image_base64=clean_b64,
                mime_type=mime_type,
                crop=req.crop,
                lang=req.lang,
            )
            return DiagnoseResponse(**out)
        except ValueError as e:
            print(f"[AgriLLM] ValueError in /diagnose: {e}")
            raise HTTPException(status_code=422, detail=str(e))
        except Exception as e:
            print(f"[AgriLLM] Exception in /diagnose: {e}")
            raise HTTPException(status_code=502, detail=f"Vision inference error: {e}")

    return app


app = create_app()
