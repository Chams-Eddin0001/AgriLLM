"""Phase 7 tests: offline market intelligence extraction, validation, impact assessment, and Market Radar API."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from agrillm.inference.server import create_app
from agrillm.webapi.market import (
    ingest_market_sources,
    validate_market_record,
)


def test_market_record_rejects_missing_source_url():
    with pytest.raises(ValueError):
        validate_market_record({
            "crop": "potato",
            "event_type": "import_export",
            "direction": "downward_price_pressure",
            "source_url": "",
            "confidence": "medium",
        })


def test_offline_market_ingestion_and_radar_filters(tmp_path, monkeypatch):
    monkeypatch.setenv("AGRILLM_DB_PATH", str(tmp_path / "p7.sqlite3"))
    app = create_app()

    with TestClient(app) as client:
        # Save user crop memory
        client.post("/api/memory", json={"category": "crops", "key": "crops", "value": "potato, olive"})

        mocked_sources = [
            {
                "title": "Government import deal of 20000 tonnes of potatoes",
                "url": "https://onagri.nat.tn/news/potato-import-2026",
                "published_at": "2026-11-20",
                "fetched_at": "2026-12-16T12:00:00Z",
                "snippet": "Tunisia approved an import deal of 20000 tonnes of potatoes to stabilize markets.",
            },
            {
                "title": "Tomato drought impact in central regions",
                "url": "https://tap.info.tn/en/tomato-drought",
                "published_at": "2026-11-18",
                "fetched_at": "2026-12-16T12:00:00Z",
                "snippet": "Drought conditions reduced tomato supply.",
            },
        ]
        inserted = ingest_market_sources(mocked_sources)
        assert inserted == 2

        # Filter by my_crops=true -> only potato (not tomato)
        res_mine = client.get("/api/market/events?my_crops=true")
        assert res_mine.status_code == 200
        events = res_mine.json()["events"]
        assert len(events) == 1
        ev = events[0]
        assert ev["crop"] == "potato"
        assert ev["direction"] == "downward_price_pressure"
        assert ev["impact"]["horizon"] == "weeks"
        assert "not a guaranteed" in ev["impact"]["disclaimer"].lower()

        # Suitability endpoint
        suit = client.get("/api/market/suitability")
        assert suit.status_code == 200
        assert any(c["crop"] == "olive" for c in suit.json()["crops"])
