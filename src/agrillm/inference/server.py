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

import hmac
import os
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


def _check_key(x_api_key: Optional[str] = Header(default=None)) -> None:
    expected = os.environ.get("AGRILLM_API_KEY")
    if not expected:
        return  # auth disabled (local dev only)
    if not x_api_key or not hmac.compare_digest(x_api_key, expected):
        raise HTTPException(status_code=401, detail="Invalid or missing API key")


def create_app() -> FastAPI:
    state: dict[str, Any] = {"gen": None}

    @asynccontextmanager
    async def lifespan(_: FastAPI):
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
        yield

    app = FastAPI(title="AgriLLM", version="0.1.0", lifespan=lifespan)

    @app.get("/health")
    def health():
        return {"status": "ok", "model_loaded": state["gen"] is not None}

    @app.post("/generate", response_model=GenerateResponse, dependencies=[Depends(_check_key)])
    def generate(req: GenerateRequest):
        gen = state["gen"]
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

    return app


app = create_app()
