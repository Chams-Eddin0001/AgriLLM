"""Phase 4 tests: hardened upload security against malicious PDF, DOCX, SVG, EXE, and image payloads."""

from __future__ import annotations

import io
import zipfile

from fastapi.testclient import TestClient
from PIL import Image

from agrillm.inference.server import create_app


def _make_valid_docx_bytes(extra_entries: dict[str, bytes] | None = None) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(
            "[Content_Types].xml",
            '<?xml version="1.0" encoding="UTF-8"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"></Types>',
        )
        zf.writestr(
            "word/document.xml",
            '<?xml version="1.0" encoding="UTF-8"?><w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body><w:p><w:r><w:t>Olive irrigation guide.</w:t></w:r></w:p></w:body></w:document>',
        )
        for k, v in (extra_entries or {}).items():
            zf.writestr(k, v)
    return buf.getvalue()


def test_malicious_uploads_rejected_and_exif_stripped(tmp_path, monkeypatch):
    monkeypatch.setenv("AGRILLM_DB_PATH", str(tmp_path / "sec.sqlite3"))
    monkeypatch.setenv("AGRILLM_USER_DATA_DIR", str(tmp_path / "users"))
    app = create_app()

    with TestClient(app) as client:
        # 1. Renamed EXE as .pdf
        r_exe = client.post(
            "/api/uploads/file",
            files={"file": ("payload.pdf", b"MZ\x90\x00\x03\x00\x00\x00", "application/pdf")},
        )
        assert r_exe.status_code == 422

        # 2. PDF containing /JavaScript
        js_pdf = b"%PDF-1.4\n1 0 obj\n<< /Type /Catalog /OpenAction << /S /JavaScript /JS (app.alert(1)) >> >>\nendobj\n%%EOF"
        r_js = client.post(
            "/api/uploads/file",
            files={"file": ("evil.pdf", js_pdf, "application/pdf")},
        )
        assert r_js.status_code == 422

        # 3. DOCX with vbaProject.bin macro
        macro_docx = _make_valid_docx_bytes({"word/vbaProject.bin": b"MACRODATA"})
        r_macro = client.post(
            "/api/uploads/file",
            files={"file": ("macro.docx", macro_docx, "application/vnd.openxmlformats-officedocument.wordprocessingml.document")},
        )
        assert r_macro.status_code == 422

        # 4. DOCX with external relationship
        ext_rels = _make_valid_docx_bytes({
            "word/_rels/document.xml.rels": b'<?xml version="1.0"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="http://example.com" Target="http://evil.example.com/x" TargetMode="External"/></Relationships>'
        })
        r_ext = client.post(
            "/api/uploads/file",
            files={"file": ("ext.docx", ext_rels, "application/vnd.openxmlformats-officedocument.wordprocessingml.document")},
        )
        assert r_ext.status_code == 422

        # 5. Zip bomb DOCX (highly compressible payload > 50x ratio)
        bomb_docx = _make_valid_docx_bytes({"word/padding.xml": b"A" * (2 * 1024 * 1024)})
        r_bomb = client.post(
            "/api/uploads/file",
            files={"file": ("bomb.docx", bomb_docx, "application/vnd.openxmlformats-officedocument.wordprocessingml.document")},
        )
        assert r_bomb.status_code == 422

        # 6. Disallowed extensions (.doc, .svg, .txt, .zip)
        for fname, content, mime in [
            ("old.doc", b"abc", "application/msword"),
            ("xss.svg", b"<svg><script>alert(1)</script></svg>", "image/svg+xml"),
            ("note.txt", b"hello", "text/plain"),
            ("arch.zip", b"PK\x03\x04", "application/zip"),
        ]:
            endpoint = "/api/uploads/photo" if fname.endswith(".svg") else "/api/uploads/file"
            assert client.post(endpoint, files={"file": (fname, content, mime)}).status_code == 422

        # 7. 100-megapixel PNG decompression bomb
        import struct, zlib

        def _png_chunk(tag: bytes, data: bytes) -> bytes:
            return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

        ihdr = struct.pack(">IIBBBBB", 10000, 10000, 8, 2, 0, 0, 0)
        mega_png = b"\x89PNG\r\n\x1a\n" + _png_chunk(b"IHDR", ihdr) + _png_chunk(b"IEND", b"")
        r_mega = client.post(
            "/api/uploads/photo",
            files={"file": ("bomb.png", mega_png, "image/png")},
        )
        assert r_mega.status_code == 422

        # 8. EXIF GPS JPEG is accepted and stripped
        img = Image.new("RGB", (24, 24), (20, 120, 20))
        exif = Image.Exif()
        exif[0x8825] = {1: "N", 2: (36, 48, 0)}
        jbuf = io.BytesIO()
        img.save(jbuf, format="JPEG", exif=exif.tobytes())
        r_ok = client.post(
            "/api/uploads/photo",
            files={"file": ("plant.jpg", jbuf.getvalue(), "image/jpeg")},
        )
        assert r_ok.status_code == 200
        saved = list((tmp_path / "users").rglob("*.jpg"))
        assert len(saved) == 1
        assert len(Image.open(saved[0]).getexif()) == 0
