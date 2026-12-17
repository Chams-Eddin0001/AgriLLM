"""
Isolated subprocess worker for extracting plain text from validated PDF/DOCX files.
Enforces memory limit (RLIMIT_AS) and parses DOCX XML with defusedxml.
"""

from __future__ import annotations

import io
import os
import resource
import sys
import zipfile


def _apply_limits() -> None:
    try:
        # 512 MB address space cap
        mem_bytes = 512 * 1024 * 1024
        resource.setrlimit(resource.RLIMIT_AS, (mem_bytes, mem_bytes))
    except Exception:
        pass


def extract_pdf_text(data: bytes, max_pages: int = 80) -> str:
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(data))
    if reader.is_encrypted:
        raise ValueError("Encrypted PDFs are not allowed.")
    pages = []
    for page in reader.pages[:max_pages]:
        txt = page.extract_text() or ""
        if txt.strip():
            pages.append(txt.strip())
    return "\n\n".join(pages)


def extract_docx_text(data: bytes) -> str:
    import defusedxml.ElementTree as ET

    parts: list[str] = []
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        if "word/document.xml" not in zf.namelist():
            raise ValueError("Missing word/document.xml")
        xml_bytes = zf.read("word/document.xml")
        root = ET.fromstring(xml_bytes)
        for elem in root.iter():
            if elem.tag.endswith("}t") and elem.text:
                parts.append(elem.text)
            elif elem.tag.endswith("}p"):
                parts.append("\n")
    return "".join(parts).strip()


def main() -> int:
    _apply_limits()
    if len(sys.argv) != 2 or sys.argv[1] not in ("pdf", "docx"):
        sys.stderr.write("Usage: doc_extract_worker.py <pdf|docx>\n")
        return 2
    kind = sys.argv[1]
    data = sys.stdin.buffer.read()
    try:
        text = extract_pdf_text(data) if kind == "pdf" else extract_docx_text(data)
        sys.stdout.write(text)
        return 0
    except Exception as exc:
        sys.stderr.write(str(exc))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
