"""Phase 6 tests: SSRF guard, redirect re-check, offline mocked web research, and claim verification."""

from __future__ import annotations

from types import SimpleNamespace

import httpx
import pytest
from fastapi.testclient import TestClient

from agrillm.inference.server import create_app
from agrillm.webapi.research import SearchProvider, run_web_research, verify_claims_against_sources
from agrillm.webapi.ssrf import SSRFBlockedError, safe_fetch_html, validate_safe_url


def test_ssrf_blocks_private_local_and_redirect():
    for bad in [
        "file:///etc/passwd",
        "http://localhost:8001/health",
        "http://127.0.0.1/admin",
        "http://10.0.0.5/",
        "http://172.16.0.1/",
        "http://192.168.1.1/",
        "http://169.254.169.254/latest/meta-data/",
        "http://[::1]/",
        "https://user:pass@example.com/",
    ]:
        with pytest.raises(SSRFBlockedError):
            validate_safe_url(bad)

    # DNS resolving to private IP
    with pytest.raises(SSRFBlockedError):
        validate_safe_url("https://evil.example.com/x", resolver=lambda _h: ["10.1.2.3"])

    # Redirect from public URL to 127.0.0.1 must be blocked
    transport = httpx.MockTransport(
        lambda req: httpx.Response(302, headers={"Location": "http://127.0.0.1/secret"})
    )
    with httpx.Client(transport=transport) as client:
        with pytest.raises(SSRFBlockedError):
            safe_fetch_html("https://93.184.216.34/start", check_robots=False, client=client)


class _MockProvider(SearchProvider):
    name = "mock"

    def search(self, query: str, max_results: int = 5) -> list[dict[str, str]]:
        return [
            {
                "title": "Blog post",
                "url": "https://93.184.216.34/blog-potato",
                "snippet": "Some blog about potatoes.",
            },
            {
                "title": "ONAGRI Potato Import Bulletin",
                "url": "https://193.95.66.10/onagri-potato",
                "snippet": "Government import deal of 20000 tonnes of potatoes.",
            },
        ]


def test_offline_research_and_claim_verification(tmp_path, monkeypatch):
    monkeypatch.setenv("AGRILLM_DB_PATH", str(tmp_path / "p6.sqlite3"))
    from agrillm.webapi.db import init_db

    init_db()

    def fake_fetch(url: str):
        if "onagri" in url:
            html = "<html><body><article><p>Published 2026-11-15. Tunisia approved an import deal of 20000 tonnes of potatoes.</p></article></body></html>"
        else:
            html = "<html><body><article><p>General potato farming tips.</p></article></body></html>"
        return url, html

    results = run_web_research(
        "potato import Tunisia",
        lang="en",
        provider=_MockProvider(),
        fetcher=fake_fetch,
    )
    assert len(results) == 2
    assert results[0]["domain"] == "193.95.66.10" or results[1]["domain"] == "193.95.66.10"

    unverified = verify_claims_against_sources(
        "According to [1], Tunisia imported 20000 tonnes of potatoes, while prices rose by 99999 millimes.",
        results,
    )
    assert any("99999" in u for u in unverified)
    assert not any("20000" in u for u in unverified)


def test_chat_with_mocked_web_research_sse(tmp_path, monkeypatch):
    monkeypatch.setenv("AGRILLM_DB_PATH", str(tmp_path / "p6chat.sqlite3"))
    import agrillm.webapi.research as research_mod

    monkeypatch.setattr(
        research_mod,
        "run_web_research",
        lambda q, lang="ar", deep=False: [
            {
                "title": "ONAGRI Bulletin",
                "url": "https://onagri.nat.tn/bulletin",
                "domain": "onagri.nat.tn",
                "published_at": "2026-11-15",
                "fetched_at": "2026-12-16T12:00:00Z",
                "snippet": "Import deal of 20000 tonnes of potatoes.",
            }
        ],
    )

    app = create_app()
    fake_gen = SimpleNamespace(
        vision_enabled=False,
        retriever=None,
        generate=lambda **kw: {
            "text": "The deal covers 20000 tonnes [1], with an estimated 88888 impact.",
            "prompt_tokens": 10,
            "new_tokens": 12,
            "stopped_by_eos": True,
            "sources": [],
        },
    )

    with TestClient(app) as client:
        app.state.gen = fake_gen
        with client.stream(
            "POST",
            "/api/chat",
            json={"messages": [{"role": "user", "content": "Potato import deal?"}], "lang": "en", "web_research": True},
        ) as resp:
            assert resp.status_code == 200
            body = "".join(resp.iter_text())
        assert "event: sources" in body
        assert "onagri.nat.tn" in body
        assert "event: verification" in body
        assert "88888" in body
