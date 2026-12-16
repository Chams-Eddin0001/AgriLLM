"""Phase 2 tests: auth (argon2id, sessions, CSRF), per-user isolation, feedback, and export."""

from __future__ import annotations

from fastapi.testclient import TestClient

from agrillm.inference.server import create_app


def test_auth_csrf_isolation_export_delete(tmp_path, monkeypatch):
    monkeypatch.setenv("AGRILLM_DB_PATH", str(tmp_path / "auth.sqlite3"))
    monkeypatch.setenv("AGRILLM_USER_DATA_DIR", str(tmp_path / "users"))
    app = create_app()

    with TestClient(app) as client_a, TestClient(app) as client_b:
        # Register User A
        res = client_a.post(
            "/api/auth/register",
            json={"email": "alice@example.com", "password": "strongpassword1", "display_name": "Alice", "ui_lang": "fr"},
        )
        assert res.status_code == 200
        csrf_a = res.json()["csrf_token"]
        assert csrf_a
        assert "agrillm_session" in client_a.cookies

        # Mutating without CSRF must fail with 403
        no_csrf = client_a.post("/api/conversations", json={"title": "Test", "lang": "fr"})
        assert no_csrf.status_code == 403

        # Mutating with CSRF succeeds
        c_res = client_a.post(
            "/api/conversations",
            json={"title": "Olive Farm", "lang": "fr"},
            headers={"x-csrf-token": csrf_a},
        )
        assert c_res.status_code == 200
        cid = c_res.json()["id"]

        # Register User B and verify isolation
        res_b = client_b.post(
            "/api/auth/register",
            json={"email": "bob@example.com", "password": "strongpassword2", "display_name": "Bob", "ui_lang": "en"},
        )
        assert res_b.status_code == 200
        csrf_b = res_b.json()["csrf_token"]

        assert client_b.get(f"/api/conversations/{cid}").status_code == 404
        assert client_b.delete(f"/api/conversations/{cid}", headers={"x-csrf-token": csrf_b}).status_code == 404

        # Feedback + export for User A
        fb = client_a.post(
            "/api/feedback",
            json={"conversation_id": cid, "message_id": "m1", "rating": 1, "note": "Helpful"},
            headers={"x-csrf-token": csrf_a},
        )
        assert fb.status_code == 200

        md_exp = client_a.get(f"/api/conversations/{cid}/export?format=md")
        assert md_exp.status_code == 200
        assert "# Olive Farm" in md_exp.text

        data_exp = client_a.get("/api/auth/export")
        assert data_exp.status_code == 200
        bundle = data_exp.json()
        assert bundle["user"]["email"] == "alice@example.com"
        assert "password_hash" not in bundle["user"]
        assert len(bundle["conversations"]) == 1

        # Delete User A account
        del_acc = client_a.delete("/api/auth/account", headers={"x-csrf-token": csrf_a})
        assert del_acc.status_code == 200
        assert client_a.get("/api/auth/me").json()["user"]["is_guest"] is True
