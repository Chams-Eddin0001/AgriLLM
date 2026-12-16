"""LLM provider abstraction: local llama.cpp (default) or OpenAI-compatible remote."""

from __future__ import annotations

import json
import os
from typing import Any, Iterator, Optional

import httpx


def get_provider_mode() -> str:
    mode = os.environ.get("AGRILLM_LLM_PROVIDER", "local").strip().lower()
    if mode == "remote" and os.environ.get("AGRILLM_REMOTE_BASE_URL"):
        return "remote"
    return "local"


def stream_chat_completion(
    gen: Any,
    messages: list[dict[str, str]],
    max_tokens: int = 512,
    temperature: float = 0.25,
    top_p: float = 0.9,
    repetition_penalty: float = 1.05,
) -> Iterator[str]:
    """
    Yield text deltas from either:
    1) OpenAI-compatible remote endpoint (if AGRILLM_LLM_PROVIDER=remote)
    2) Local GGUFGenerator (`gen.llm.create_chat_completion(..., stream=True)` under `gen._lock`)
    3) Fallback `gen.generate(...)` for scratch/mock generators in tests
    """
    if get_provider_mode() == "remote":
        yield from _stream_remote_openai(
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
        )
        return

    if gen is None:
        raise RuntimeError("No local model loaded and remote LLM provider is not configured.")

    # Local GGUFGenerator path
    if hasattr(gen, "llm") and hasattr(gen.llm, "create_chat_completion"):
        lock = getattr(gen, "_lock", None)
        if lock is not None:
            lock.acquire()
        try:
            stream = gen.llm.create_chat_completion(
                messages=messages,
                max_tokens=max_tokens,
                temperature=temperature if temperature > 0 else 0.0,
                top_p=top_p,
                repeat_penalty=repetition_penalty,
                stream=True,
            )
            for chunk in stream:
                choices = chunk.get("choices") or []
                if not choices:
                    continue
                delta = choices[0].get("delta") or {}
                text = delta.get("content")
                if text:
                    yield text
        finally:
            if lock is not None:
                lock.release()
        return

    # Fallback for mock or non-GGUF generators
    last_user = ""
    for m in reversed(messages):
        if m.get("role") == "user":
            last_user = m.get("content", "")
            break
    out = gen.generate(
        prompt=last_user,
        max_new_tokens=min(max_tokens, 512),
        temperature=temperature,
        top_p=top_p,
        repetition_penalty=repetition_penalty,
    )
    text = out.get("text", "")
    # Emit in small chunks so SSE streaming works uniformly
    step = 24
    for i in range(0, len(text), step):
        yield text[i:i + step]


def complete_chat_json(
    gen: Any,
    messages: list[dict[str, str]],
    schema: Optional[dict[str, Any]] = None,
    max_tokens: int = 512,
    temperature: float = 0.1,
) -> str:
    """Synchronous non-streaming completion (used for structured market extraction)."""
    if get_provider_mode() == "remote":
        chunks = list(
            _stream_remote_openai(
                messages=messages,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=0.9,
            )
        )
        return "".join(chunks)

    if gen is None:
        raise RuntimeError("No local model loaded.")

    if hasattr(gen, "llm") and hasattr(gen.llm, "create_chat_completion"):
        kwargs: dict[str, Any] = {
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature if temperature > 0 else 0.0,
        }
        if schema is not None:
            kwargs["response_format"] = {"type": "json_object", "schema": schema}
        with gen._lock:
            resp = gen.llm.create_chat_completion(**kwargs)
        return resp["choices"][0]["message"].get("content", "")

    last_user = next((m["content"] for m in reversed(messages) if m["role"] == "user"), "")
    return gen.generate(prompt=last_user, max_new_tokens=min(max_tokens, 512)).get("text", "")


def _stream_remote_openai(
    messages: list[dict[str, str]],
    max_tokens: int,
    temperature: float,
    top_p: float,
) -> Iterator[str]:
    base_url = os.environ["AGRILLM_REMOTE_BASE_URL"].rstrip("/")
    api_key = os.environ.get("AGRILLM_REMOTE_API_KEY", "")
    model = os.environ.get("AGRILLM_REMOTE_MODEL", "gpt-4o-mini")
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "stream": True,
    }
    with httpx.Client(timeout=60.0) as client:
        with client.stream("POST", f"{base_url}/chat/completions", headers=headers, json=payload) as resp:
            resp.raise_for_status()
            for line in resp.iter_lines():
                if not line or not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if data_str == "[DONE]":
                    break
                try:
                    obj = json.loads(data_str)
                except json.JSONDecodeError:
                    continue
                choices = obj.get("choices") or []
                if choices:
                    content = (choices[0].get("delta") or {}).get("content")
                    if content:
                        yield content
