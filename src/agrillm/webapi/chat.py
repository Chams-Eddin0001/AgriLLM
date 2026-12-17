"""Multi-turn SSE chat & conversation history router for AgriLLM Web App."""

from __future__ import annotations

import json
import os
import uuid
from datetime import datetime, timezone
from typing import Any, Iterator, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from agrillm.inference.llm_backend import OFFTOPIC_REFUSAL, SYSTEM, detect_lang
from agrillm.webapi.db import get_conn
from agrillm.webapi.llm_provider import stream_chat_completion
from agrillm.webapi.token_budget import build_budgeted_messages

router = APIRouter(prefix="/api", tags=["chat"])

WEB_SYSTEM_SUFFIX = {
    "en": (
        "You are running inside the standalone AgriLLM web assistant (not AgriConnect). "
        "Be clear, structured, and practical for Tunisian farmers and agronomists. "
        "When citing web sources, use [1], [2], etc. Never fabricate numbers, dates, or URLs."
    ),
    "fr": (
        "Vous opérez dans l'assistant web autonome AgriLLM (indépendant d'AgriConnect). "
        "Soyez clair, structuré et pratique pour les agriculteurs et agronomes tunisiens. "
        "Pour les sources web, citez [1], [2], etc. N'inventez jamais de chiffres, dates ou URL."
    ),
    "ar": (
        "أنت تعمل داخل تطبيق الويب المستقل AgriLLM (منفصل عن AgriConnect). "
        "كن واضحاً ومنظماً وعملياً للفلاحين والمهندسين الفلاحيين في تونس. "
        "عند الاستشهاد بمصادر الويب استخدم [1]، [2]، إلخ. لا تخترع أبداً أرقاماً أو تواريخ أو روابط."
    ),
}


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sse_event(event: str, data: Any) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def _auto_title(text: str, max_len: int = 56) -> str:
    cleaned = " ".join((text or "").split())
    if not cleaned:
        return "New chat"
    if len(cleaned) <= max_len:
        return cleaned
    return cleaned[: max_len - 1].rstrip() + "…"


class ChatMessageIn(BaseModel):
    role: str = Field(..., pattern="^(user|assistant|system)$")
    content: str = Field(..., min_length=1, max_length=12000)


class ChatRequest(BaseModel):
    conversation_id: Optional[str] = None
    messages: list[ChatMessageIn] = Field(..., min_length=1, max_length=100)
    lang: Optional[str] = Field(None, pattern="^(ar|tn|fr|en)$")
    max_new_tokens: int = Field(512, ge=16, le=1024)
    temperature: float = Field(0.25, ge=0.0, le=1.5)
    web_research: bool = False
    deep_research: bool = False
    crop: Optional[str] = Field(None, max_length=80)
    attachment_ids: list[str] = Field(default_factory=list, max_length=10)


class ConversationCreate(BaseModel):
    title: str = Field("New chat", min_length=1, max_length=120)
    lang: str = Field("ar", pattern="^(ar|tn|fr|en)$")


class ConversationPatch(BaseModel):
    title: Optional[str] = Field(None, min_length=1, max_length=120)
    pinned: Optional[bool] = None
    lang: Optional[str] = Field(None, pattern="^(ar|tn|fr|en)$")


def _ensure_local_default_user(conn) -> str:
    """Ensure a local fallback user exists when session auth is not active (dev/P1)."""
    uid = "local-default"
    row = conn.execute("SELECT id FROM users WHERE id = ?", (uid,)).fetchone()
    if not row:
        conn.execute(
            "INSERT INTO users (id, email, display_name, password_hash, ui_lang, theme, memory_enabled, created_at) "
            "VALUES (?, ?, ?, ?, 'ar', 'light', 1, ?)",
            (uid, "local@agrillm.local", "Farmer", "!disabled!", _now_iso()),
        )
    return uid


def get_current_user_id_optional(request: Request) -> str:
    """
    Resolve authenticated user_id:
    1) Verified Supabase JWT (`Authorization: Bearer ...`) -> `sub`
    2) Legacy local session cookie (when Supabase auth is not required)
    3) Local fallback user in dev when AGRILLM_REQUIRE_SUPABASE_AUTH != 1
    """
    from agrillm.webapi.supabase_auth import resolve_supabase_user_id

    supa_uid = resolve_supabase_user_id(request, required=False)
    if supa_uid:
        return supa_uid

    from agrillm.webapi.auth import resolve_session
    from agrillm.webapi.security import verify_csrf

    sess = resolve_session(request)
    if sess:
        if request.method.upper() in ("POST", "PUT", "PATCH", "DELETE"):
            verify_csrf(sess["csrf_token"], request.headers.get("x-csrf-token"))
        return sess["user_id"]
    with get_conn() as conn:
        return _ensure_local_default_user(conn)


@router.get("/conversations")
def list_conversations(
    request: Request,
    q: Optional[str] = Query(None, max_length=120),
    user_id: str = Depends(get_current_user_id_optional),
):
    from agrillm.webapi.store import list_conversations as store_list_convs

    return {"conversations": store_list_convs(user_id, q=q)}


@router.post("/conversations")
def create_conversation(
    body: ConversationCreate,
    user_id: str = Depends(get_current_user_id_optional),
):
    from agrillm.webapi.store import create_conversation as store_create_conv

    return store_create_conv(user_id, title=body.title, lang=body.lang)


@router.get("/conversations/{conversation_id}")
def get_conversation(
    conversation_id: str,
    user_id: str = Depends(get_current_user_id_optional),
):
    from agrillm.webapi.store import get_conversation_detail

    detail = get_conversation_detail(user_id, conversation_id)
    if not detail:
        raise HTTPException(status_code=404, detail="Conversation not found")
    return detail


@router.patch("/conversations/{conversation_id}")
def patch_conversation(
    conversation_id: str,
    body: ConversationPatch,
    user_id: str = Depends(get_current_user_id_optional),
):
    from agrillm.webapi.store import patch_conversation as store_patch_conv

    updated = store_patch_conv(
        user_id,
        conversation_id,
        title=body.title,
        pinned=body.pinned,
        lang=body.lang,
    )
    if not updated:
        raise HTTPException(status_code=404, detail="Conversation not found")
    return {"conversation": updated}


@router.delete("/conversations/{conversation_id}")
def delete_conversation(
    conversation_id: str,
    user_id: str = Depends(get_current_user_id_optional),
):
    from agrillm.webapi.store import delete_conversation as store_delete_conv

    if not store_delete_conv(user_id, conversation_id):
        raise HTTPException(status_code=404, detail="Conversation not found")
    return {"deleted": True, "id": conversation_id}


@router.post("/chat")
def chat_sse(
    req: ChatRequest,
    request: Request,
    user_id: str = Depends(get_current_user_id_optional),
):
    gen = getattr(request.app.state, "gen", None)
    if gen is None and hasattr(request.app, "extra"):
        gen = request.app.extra.get("gen")

    last_user_msg = next((m.content for m in reversed(req.messages) if m.role == "user"), "")
    if not last_user_msg.strip():
        raise HTTPException(status_code=422, detail="At least one user message is required.")

    lang_eff = "ar" if req.lang == "tn" else (req.lang or detect_lang(last_user_msg))
    now = _now_iso()

    from agrillm.webapi.store import (
        create_conversation as store_create_conv,
        get_conversation_detail,
        insert_message,
        patch_conversation as store_patch_conv,
    )

    conv_id = req.conversation_id
    rolling_summary = ""
    if conv_id:
        detail = get_conversation_detail(user_id, conv_id)
        if not detail:
            raise HTTPException(status_code=404, detail="Conversation not found")
        rolling_summary = detail["conversation"].get("rolling_summary") or ""
        conv_title = detail["conversation"].get("title") or "New chat"
        if conv_title in ("New chat", "محادثة جديدة", "Nouvelle discussion"):
            conv_title = _auto_title(last_user_msg)
            store_patch_conv(user_id, conv_id, title=conv_title)
    else:
        conv_title = _auto_title(last_user_msg)
        created = store_create_conv(user_id, title=conv_title, lang=req.lang or lang_eff)
        conv_id = created["id"]

    user_msg_id = str(uuid.uuid4())
    assistant_msg_id = str(uuid.uuid4())
    insert_message(user_msg_id, conv_id, user_id, "user", last_user_msg, {"attachment_ids": req.attachment_ids})

    def event_stream() -> Iterator[str]:
        reasoning_steps: list[dict[str, str]] = []
        yield _sse_event(
            "meta",
            {
                "conversation_id": conv_id,
                "user_message_id": user_msg_id,
                "assistant_message_id": assistant_msg_id,
                "title": conv_title,
                "lang": lang_eff,
            },
        )

        # 0. Defense-in-depth Agriculture-Only Scope Guard (Layer 1 + Layer 2 follow-up)
        from agrillm.webapi.scope_guard import check_input_scope, check_output_scope, get_refusal_message

        retriever = getattr(gen, "retriever", None)
        prev_user_msgs = [m.content for m in req.messages[:-1] if m.role == "user"]
        previous_in_scope = bool(prev_user_msgs and check_input_scope(prev_user_msgs[-1], previous_in_scope=False, retriever=retriever)[0])
        allowed, scope_reason = check_input_scope(last_user_msg, previous_in_scope=previous_in_scope, retriever=retriever)
        if not allowed:
            refusal = get_refusal_message(scope_reason, lang_eff)
            step_ref = {"step": "guard", "detail": f"Blocked by agriculture-only scope guard ({scope_reason})."}
            reasoning_steps.append(step_ref)
            yield _sse_event("reasoning", step_ref)
            yield _sse_event("token", {"text": refusal})
            _save_assistant_message(
                assistant_msg_id,
                conv_id,
                user_id,
                refusal,
                {"reasoning": reasoning_steps, "sources": {"rag": [], "web": [], "docs": []}},
                rolling_summary,
            )
            yield _sse_event("done", {"message_id": assistant_msg_id, "title": conv_title, "stopped": False})
            return

        # 1. Local RAG retrieval
        rag_hits: list[dict[str, Any]] = []
        if retriever is not None:
            step = {"step": "retrieve", "detail": "Searching agricultural knowledge base (RAG)..."}
            reasoning_steps.append(step)
            yield _sse_event("reasoning", step)
            rag_hits = retriever.search(last_user_msg, k=3)

        rag_snippets = [h["text"] for h in rag_hits]
        rag_sources = [
            {"doc_id": h.get("doc_id", ""), "title": h.get("title", ""), "source": h.get("source", ""), "score": round(float(h.get("score", 0.0)), 3)}
            for h in rag_hits
        ]

        # 1b. Uploaded user document RAG (untrusted data only)
        from agrillm.webapi.uploads import search_user_doc_chunks

        doc_hits = search_user_doc_chunks(user_id=user_id, query=last_user_msg, gen=gen, conversation_id=conv_id, k=3)
        if doc_hits:
            step_docs = {"step": "docs", "detail": f"Retrieved {len(doc_hits)} excerpt(s) from uploaded files."}
            reasoning_steps.append(step_docs)
            yield _sse_event("reasoning", step_docs)
        doc_snippets = [f"[{d['filename']}] {d['snippet']}" for d in doc_hits]

        # 1c. User memory (transparent, never saved silently)
        from agrillm.webapi.memory import extract_memory_proposals, format_memory_block, get_active_memory

        mem_enabled, mem_items = get_active_memory(user_id)
        memory_block = format_memory_block(mem_items) if (mem_enabled and mem_items) else ""
        memory_used = bool(memory_block)
        if memory_used:
            step_mem = {"step": "memory", "detail": f"Applied saved farm profile ({len(mem_items)} fact(s))."}
            reasoning_steps.append(step_mem)
            yield _sse_event("reasoning", step_mem)
        memory_proposals = extract_memory_proposals(last_user_msg, mem_items) if mem_enabled else []

        # 1d. Optional Web Research (budgeted, SSRF-safe, cited)
        web_sources: list[dict[str, Any]] = []
        web_snippets: list[str] = []
        if req.web_research or req.deep_research:
            from agrillm.webapi.research import run_web_research, verify_claims_against_sources

            step_search = {
                "step": "search",
                "detail": "Deep research: searching web sources..." if req.deep_research else "Searching web sources...",
            }
            reasoning_steps.append(step_search)
            yield _sse_event("reasoning", step_search)

            web_sources = run_web_research(last_user_msg, lang=lang_eff, deep=req.deep_research)
            if web_sources:
                step_read = {
                    "step": "read",
                    "detail": f"Read {len(web_sources)} source(s): {', '.join(s['domain'] for s in web_sources)}",
                }
                reasoning_steps.append(step_read)
                yield _sse_event("reasoning", step_read)
                web_snippets = [
                    f"{s['title']} ({s['domain']}, {s.get('published_at') or 'date unknown'}): {s['snippet']}"
                    for s in web_sources
                ]
            else:
                step_none = {
                    "step": "search",
                    "detail": "No web sources found; answering without inventing external sources.",
                }
                reasoning_steps.append(step_none)
                yield _sse_event("reasoning", step_none)

        # 2. Token-budgeted multi-turn prompt
        n_ctx = int(os.environ.get("AGRILLM_CTX_SIZE", "3584"))
        sys_prompt = f"{SYSTEM.get(lang_eff, SYSTEM['en'])}\n\n{WEB_SYSTEM_SUFFIX.get(lang_eff, WEB_SYSTEM_SUFFIX['en'])}"
        low_q = last_user_msg.lower()
        if any(k in low_q for k in ("price", "market", "plant", "grow", "crop", "import", "export", "سعر", "سوق", "زراعة", "محصول", "prix", "marché", "culture", "planter")):
            from agrillm.webapi.crop_suitability import build_crop_advice_guidance

            sys_prompt += "\n\n" + build_crop_advice_guidance(lang_eff, mem_items)
        if (req.web_research or req.deep_research) and not web_sources:
            sys_prompt += "\nNote: Web search returned no verified sources. State this clearly and do NOT invent URLs or statistics."
        history_dicts = [{"role": m.role, "content": m.content} for m in req.messages]
        budgeted_msgs, new_summary, est_tokens = build_budgeted_messages(
            system_prompt=sys_prompt,
            history=history_dicts,
            rolling_summary=rolling_summary,
            rag_snippets=rag_snippets,
            doc_snippets=doc_snippets,
            web_snippets=web_snippets,
            memory_block=memory_block,
            n_ctx=n_ctx,
            max_new_tokens=req.max_new_tokens,
        )

        step_gen = {
            "step": "generate",
            "detail": f"Generating response (~{est_tokens} prompt tokens, {len(rag_sources)} RAG refs)",
        }
        reasoning_steps.append(step_gen)
        yield _sse_event("reasoning", step_gen)

        if rag_sources or doc_hits or web_sources:
            yield _sse_event("sources", {"rag": rag_sources, "web": web_sources, "docs": doc_hits})

        # 3. Stream tokens
        full_text_parts: list[str] = []
        try:
            for chunk in stream_chat_completion(
                gen=gen,
                messages=budgeted_msgs,
                max_tokens=req.max_new_tokens,
                temperature=req.temperature,
            ):
                full_text_parts.append(chunk)
                yield _sse_event("token", {"text": chunk})
        except Exception as exc:
            err_msg = f"Generation error: {exc}"
            yield _sse_event("error", {"detail": err_msg})
            if not full_text_parts:
                full_text_parts.append(err_msg)

        full_text = "".join(full_text_parts).strip()
        full_text, was_replaced = check_output_scope(full_text, lang_eff)
        if was_replaced:
            step_out = {"step": "output_guard", "detail": "Output replaced by agriculture-only guardrail."}
            reasoning_steps.append(step_out)
            yield _sse_event("reasoning", step_out)
            yield _sse_event("replace", {"text": full_text})
        unverified_claims: list[str] = []
        if web_sources:
            from agrillm.webapi.research import verify_claims_against_sources

            unverified_claims = verify_claims_against_sources(full_text, web_sources)
            step_ver = {
                "step": "verify",
                "detail": (
                    f"Flagged {len(unverified_claims)} unverified numeric claim(s)."
                    if unverified_claims
                    else "All numeric claims matched cited sources."
                ),
            }
            reasoning_steps.append(step_ver)
            yield _sse_event("reasoning", step_ver)
            yield _sse_event("verification", {"unverified_claims": unverified_claims})

        if memory_proposals:
            yield _sse_event("memory_proposals", {"proposals": memory_proposals})
        _save_assistant_message(
            assistant_msg_id,
            conv_id,
            user_id,
            full_text,
            {
                "reasoning": reasoning_steps,
                "sources": {"rag": rag_sources, "web": web_sources, "docs": doc_hits},
                "unverified_claims": unverified_claims,
                "memory_used": memory_used,
                "memory_proposals": memory_proposals,
            },
            new_summary,
        )
        yield _sse_event("done", {"message_id": assistant_msg_id, "title": conv_title, "stopped": False, "memory_used": memory_used})

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


def _save_assistant_message(
    msg_id: str,
    conv_id: str,
    user_id: str,
    content: str,
    metadata: dict[str, Any],
    rolling_summary: str,
) -> None:
    from agrillm.webapi.store import insert_message

    insert_message(msg_id, conv_id, user_id, "assistant", content, metadata, rolling_summary=rolling_summary)
