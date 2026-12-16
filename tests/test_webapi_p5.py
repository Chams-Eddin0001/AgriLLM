"""Phase 5 tests: transparent memory CRUD, PII guard, proposals, and toggle."""

from __future__ import annotations

from types import SimpleNamespace

from fastapi.testclient import TestClient

from agrillm.inference.server import create_app


def test_memory_crud_pii_guard_and_chat_proposals(tmp_path, monkeypatch):
    monkeypatch.setenv("AGRILLM_DB_PATH", str(tmp_path / "p5.sqlite3"))
    app = create_app()
    fake_gen = SimpleNamespace(
        vision_enabled=False,
        retriever=None,
        generate=lambda **kw: {
            "text": "For olives in Kairouan with drip irrigation, irrigate early morning.",
            "prompt_tokens": 10,
            "new_tokens": 12,
            "stopped_by_eos": True,
            "sources": [],
        },
    )

    with TestClient(app) as client:
        app.state.gen = fake_gen

        # Chat proposes memory without saving silently
        with client.stream(
            "POST",
            "/api/chat",
            json={"messages": [{"role": "user", "content": "I grow olive on 5 ha in Kairouan with drip irrigation."}], "lang": "en"},
        ) as resp:
            body = "".join(resp.iter_text())
        assert "event: memory_proposals" in body
        assert "Kairouan" in body
        assert client.get("/api/memory").json()["items"] == []

        # PII guard blocks phone, CIN, GPS, password
        for bad_val in ["+216 98 123 456", "09876543", "36.8065, 10.1815", "my password is 123"]:
            res_bad = client.post("/api/memory", json={"category": "notes", "key": "note", "value": bad_val})
            assert res_bad.status_code == 422

        # Save valid memory
        res_ok = client.post("/api/memory", json={"category": "governorate", "key": "governorate", "value": "Kairouan"})
        assert res_ok.status_code == 200
        mid = res_ok.json()["id"]

        # Next chat uses memory
        with client.stream(
            "POST",
            "/api/chat",
            json={"messages": [{"role": "user", "content": "When should I irrigate?"}], "lang": "en"},
        ) as resp2:
            body2 = "".join(resp2.iter_text())
        assert '"memory_used": true' in body2

        # Disable memory globally
        client.patch("/api/settings", json={"memory_enabled": False})
        with client.stream(
            "POST",
            "/api/chat",
            json={"messages": [{"role": "user", "content": "When should I irrigate?"}], "lang": "en"},
        ) as resp3:
            body3 = "".join(resp3.iter_text())
        assert '"memory_used": false' in body3

        # Edit & delete & forget everything
        assert client.patch(f"/api/memory/{mid}", json={"value": "Sfax"}).status_code == 200
        assert client.delete("/api/memory").status_code == 200
        assert client.get("/api/memory").json()["items"] == []
