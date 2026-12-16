"""Phase 3 tests: photo EXIF stripping & diagnosis, file validation, extraction, and doc RAG."""

from __future__ import annotations

import io
from types import SimpleNamespace

import openpyxl
from docx import Document
from fastapi.testclient import TestClient
from PIL import Image

from agrillm.inference.server import create_app


def _make_jpeg_with_exif() -> bytes:
    img = Image.new("RGB", (32, 32), color=(40, 140, 40))
    exif = Image.Exif()
    exif[0x010F] = "TestCamera"
    exif[0x8825] = {1: "N", 2: (36, 48, 0)}  # GPSInfo tag
    buf = io.BytesIO()
    img.save(buf, format="JPEG", exif=exif.tobytes())
    return buf.getvalue()


def test_photo_upload_strips_exif_and_validates_magic_bytes(tmp_path, monkeypatch):
    monkeypatch.setenv("AGRILLM_DB_PATH", str(tmp_path / "p3.sqlite3"))
    monkeypatch.setenv("AGRILLM_USER_DATA_DIR", str(tmp_path / "users"))
    app = create_app()
    fake_gen = SimpleNamespace(
        vision_enabled=True,
        retriever=None,
        diagnose=lambda **kw: {
            "is_plant": True,
            "crop": kw.get("crop") or "olive",
            "likely_disease": "Olive peacock spot",
            "confidence": 0.81,
            "visible_signs": ["Dark spots"],
            "candidates": [{"disease_id": "olive_peacock_spot", "display_name": "Peacock spot", "likelihood": "high", "matching_signs": "spots"}],
            "diagnosis_status": "preliminary",
            "symptoms": ["Dark circular spots"],
            "cure": {"organic": ["Copper"], "chemical": [], "prevention": ["Pruning"]},
            "needs_better_photo": False,
            "disclaimer": "Confirm with engineer",
        },
    )

    with TestClient(app) as client:
        app.state.gen = fake_gen
        # Reject invalid magic bytes
        bad = client.post("/api/uploads/photo", files={"file": ("evil.jpg", b"not-a-jpeg", "image/jpeg")})
        assert bad.status_code == 422

        # Valid JPEG with EXIF -> EXIF stripped on disk
        jpg_bytes = _make_jpeg_with_exif()
        ok = client.post(
            "/api/uploads/photo",
            files={"file": ("leaf.jpg", jpg_bytes, "image/jpeg")},
            data={"crop": "olive", "lang": "en"},
        )
        assert ok.status_code == 200
        data = ok.json()
        assert data["diagnosis"]["likely_disease"] == "Olive peacock spot"

        saved_files = list((tmp_path / "users").rglob("*.jpg"))
        assert len(saved_files) == 1
        saved_img = Image.open(saved_files[0])
        assert len(saved_img.getexif()) == 0


def test_file_upload_validation_extraction_and_rag(tmp_path, monkeypatch):
    monkeypatch.setenv("AGRILLM_DB_PATH", str(tmp_path / "p3docs.sqlite3"))
    monkeypatch.setenv("AGRILLM_USER_DATA_DIR", str(tmp_path / "users"))
    app = create_app()
    fake_gen = SimpleNamespace(
        vision_enabled=False,
        retriever=None,
        generate=lambda **kw: {
            "text": "Based on your uploaded report, drip irrigation is scheduled at 4 L/h.",
            "prompt_tokens": 12,
            "new_tokens": 10,
            "stopped_by_eos": True,
            "sources": [],
        },
    )

    with TestClient(app) as client:
        app.state.gen = fake_gen
        # Fake .docx with invalid magic bytes rejected
        bad_docx = client.post("/api/uploads/file", files={"file": ("fake.docx", b"plain text", "application/vnd.openxmlformats-officedocument.wordprocessingml.document")})
        assert bad_docx.status_code == 422

        # Real DOCX
        doc = Document()
        doc.add_paragraph("Olive drip irrigation schedule: 4 liters per hour in Kairouan.")
        docx_buf = io.BytesIO()
        doc.save(docx_buf)
        res_docx = client.post(
            "/api/uploads/file",
            files={"file": ("irrigation.docx", docx_buf.getvalue(), "application/vnd.openxmlformats-officedocument.wordprocessingml.document")},
        )
        assert res_docx.status_code == 200
        assert res_docx.json()["chunk_count"] >= 1

        # Real XLSX
        wb = openpyxl.Workbook()
        ws = wb.active
        ws.append(["Crop", "Yield_kg_ha"])
        ws.append(["Tomato", 45000])
        xlsx_buf = io.BytesIO()
        wb.save(xlsx_buf)
        res_xlsx = client.post(
            "/api/uploads/file",
            files={"file": ("yields.xlsx", xlsx_buf.getvalue(), "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")},
        )
        assert res_xlsx.status_code == 200

        # Chat retrieves uploaded docs
        with client.stream(
            "POST",
            "/api/chat",
            json={"messages": [{"role": "user", "content": "What is my drip irrigation schedule?"}], "lang": "en"},
        ) as resp:
            assert resp.status_code == 200
            body = "".join(resp.iter_text())
        assert "event: sources" in body
        assert "irrigation.docx" in body
