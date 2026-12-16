"""Phase 1 tests: SQLite persistence, token budgeting, conversation CRUD, and SSE /api/chat."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from agrillm.inference.server import create_app
from agrillm.webapi.token_budget import build_budgeted_messages, estimate_messages_tokens


def test_token_budget_never_overflows():
    long_history = [
        {"role": "user" if i % 2 == 0 else "assistant", "content": f"Turn {i}: " + ("olive tree irrigation " * 40)}
        for i in range(31)
    ]
    msgs, summary, est = build_budgeted_messages(
        system_prompt="You are AgriLLM.",
        history=long_history,
        rag_snippets=["Snippet A " * 60, "Snippet B " * 60],
        n_ctx=1024,
        max_new_tokens=256,
    )
    assert est <= 1024 - 256
    assert msgs[0]["role"] == "system"
    assert msgs[-1]["role"] == "user"
    assert summary != ""


def test_chat_sse_and_conversation_history(tmp_path, monkeypatch):
    monkeypatch.setenv("AGRILLM_DB_PATH", str(tmp_path / "test.sqlite3"))
    app = create_app()
    fake_gen = SimpleNamespace(
        vision_enabled=False,
        retriever=None,
        generate=lambda **kw: {
            "text": "سقي الزيتون يكون بانتظام في الصيف.",
            "prompt_tokens": 10,
            "new_tokens": 8,
            "stopped_by_eos": True,
            "sources": [],
        },
    )

    with TestClient(app) as client:
        app.state.gen = fake_gen

        with client.stream(
            "POST",
            "/api/chat",
            json={
                "messages": [{"role": "user", "content": "كيف أسقي الزيتون؟"}],
                "lang": "ar",
            },
        ) as resp:
            assert resp.status_code == 200
            assert "text/event-stream" in resp.headers["content-type"]
            body = "".join(resp.iter_text())

        assert "event: meta" in body
        assert "event: reasoning" in body
        assert "event: token" in body
        assert "event: done" in body
        assert "سقي الزيتون" in body

        convs = client.get("/api/conversations").json()["conversations"]
        assert len(convs) == 1
        cid = convs[0]["id"]
        assert "كيف أسقي الزيتون" in convs[0]["title"]

        # Rename & pin
        patch_res = client.patch(f"/api/conversations/{cid}", json={"title": "ري الزيتون", "pinned": True})
        assert patch_res.status_code == 200
        assert patch_res.json()["conversation"]["pinned"] == 1

        # Search
        search_res = client.get("/api/conversations?q=الزيتون").json()["conversations"]
        assert len(search_res) == 1

        # Detail
        detail = client.get(f"/api/conversations/{cid}").json()
        assert len(detail["messages"]) == 2

        # Delete
        del_res = client.delete(f"/api/conversations/{cid}")
        assert del_res.status_code == 200
        assert client.get("/api/conversations").json()["conversations"] == []
