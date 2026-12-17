# AgriLLM Standalone Web Application

A standalone, ChatGPT/Claude-style multilingual agricultural assistant for Tunisia (Arabic, French, English) built on top of AgriLLM's local Gemma 3 4B GGUF model, `multilingual-e5-small` RAG index, and ONNX plant-disease vision classifier. It is completely independent of AgriConnect.

---

## Architecture

- **Frontend (`web/`)**: Next.js 15 (App Router), TypeScript, Tailwind CSS, PWA (`manifest.webmanifest` + `sw.js`).
  - Browser requests never see backend API keys; `web/src/app/api/[...path]/route.ts` proxies `/api/*` requests server-side to FastAPI and streams Server-Sent Events (SSE).
  - Full RTL/LTR support (`dir="auto"` per message + UI language switcher `ar` / `fr` / `en`), dark/light mode, Markdown + code blocks, Markdown & printable PDF export, and thumbs up/down feedback.
- **Backend (`src/agrillm/webapi/`)**: Mounted onto `src/agrillm/inference/server.py` (existing `/health`, `/generate`, and `/diagnose` endpoints remain unchanged).
  - `db.py`: SQLite (WAL mode) at `data/user/agrillm.sqlite3` with tables `users`, `sessions`, `conversations`, `messages`, `attachments`, `documents`, `doc_chunks`, `memory_items`, `research_cache`, `market_events`, `feedback`.
  - `token_budget.py`: Fits system prompt, farm memory, RAG/doc/web snippets, rolling summary, and recent turns inside `AGRILLM_CTX_SIZE` (default `3584`).
  - `llm_provider.py`: Streams from local `llama-cpp-python` (`GGUFGenerator`) under its threading lock, or an optional OpenAI-compatible remote endpoint.
  - `auth.py` & `security.py`: Argon2id password hashing, `httpOnly` `SameSite=Lax` session cookies, CSRF tokens, sliding-window rate limiting, strict CORS, JSON data export (`/api/auth/export`), and cascading account deletion (`/api/auth/account`).
  - `uploads.py`: Photo diagnosis (magic-byte check, max 4 MB, EXIF/GPS stripped via Pillow before saving) and document RAG (`PDF`, `DOCX`, `TXT`, `CSV`, `XLSX`, max 10 MB, reusing the loaded `e5` embedder).
  - `memory.py`: Transparent farm memory (`governorate`, `crops`, `farm_area`, `irrigation`, `soil`, `language`, `notes`) with `"Remember this?"` proposals (never saved silently), PII guard (blocks phone numbers, CIN IDs, passwords, precise GPS), and `"Forget everything"`.
  - `ssrf.py` & `research.py`: SSRF-safe web research (blocks localhost/private/link-local IPs, re-checks after redirects, obeys `robots.txt`, size/time caps, TTL cache), official Tunisian domain boosts (`agriculture.tn`, `onagri.nat.tn`, `ins.tn`, `tap.info.tn`, `iort.tn`, `fao.org`), and numeric claim verification (`unverified` flagging).
  - `market.py` & `crop_suitability.py`: Structured crop event extraction, Market Radar (`/market`), curated Tunisian crop-suitability table, and 7-step crop advice template with herding-risk and dosage guards.

---

## Environment Variables

Copy `.env.example` to `.env` and customize:

| Variable | Default | Description |
| --- | --- | --- |
| `AGRILLM_API_KEY` | *(empty)* | Shared secret between Next.js server proxy and FastAPI (`x-api-key`) |
| `AGRILLM_DB_PATH` | `data/user/agrillm.sqlite3` | SQLite database path |
| `AGRILLM_USER_DATA_DIR` | `data/user` | Directory for EXIF-stripped user photo uploads |
| `AGRILLM_CTX_SIZE` | `3584` | Context window budget for Gemma 3 4B |
| `AGRILLM_GPU_LAYERS` | `0` | GPU layers (`0` recommended on 2 GB VRAM when using vision) |
| `AGRILLM_LLM_PROVIDER` | `local` | `local` (llama.cpp) or `remote` (OpenAI-compatible) |
| `AGRILLM_REMOTE_BASE_URL` | *(empty)* | Remote OpenAI-compatible base URL (when `remote`) |
| `AGRILLM_REMOTE_API_KEY` | *(empty)* | Remote API key (never exposed to browser) |
| `AGRILLM_SEARCH_PROVIDER` | `searxng` | `searxng` (self-hosted, free), `tavily` (1,000 free credits/mo, no CC), or `brave` ($5/mo credit, CC required) |
| `SEARXNG_URL` | `http://127.0.0.1:8080` | Self-hosted SearXNG URL |
| `AGRILLM_ENABLE_MARKET_JOB` | `0` | Set `1` to enable the daily background market scan |
| `AGRILLM_STT_URL` | `http://127.0.0.1:8002` | Optional isolated local `faster-whisper` STT service |

---

## How to Run

### 1. Start the Web App (Backend + Frontend)

```bash
chmod +x scripts/serve_web.sh
./scripts/serve_web.sh
```

Then open `http://127.0.0.1:3000`.

### 2. Optional: Self-Hosted SearXNG (for Web Research & Market Radar)

```bash
docker compose up -d searxng
```

### 3. Optional: Local Speech-to-Text (`faster-whisper`)

`faster-whisper` / `ctranslate2` may not publish prebuilt wheels for Python 3.14. To keep the main `.venv` intact, run `scripts/stt_service.py` in a separate Python 3.12/3.13 virtual environment:

```bash
python3.13 -m venv .venv-stt
.venv-stt/bin/pip install fastapi uvicorn python-multipart faster-whisper
.venv-stt/bin/uvicorn scripts.stt_service:app --host 127.0.0.1 --port 8002
```

The STT service lazy-loads the Whisper model on first request and automatically unloads it after 120 seconds of idle time to conserve RAM.

> **Note on Tunisian Derja**: Whisper's speech-to-text accuracy on Tunisian Derja (`ar-TN`) is significantly weaker than Standard Arabic, French, or English. Users can also opt into the browser Web Speech API fast path (which may send audio to the browser vendor).

---

## Related Documentation
- **Supabase Setup (New Standalone Project)**: [docs/SUPABASE_SETUP.md](file:///home/kali/Desktop/projects/AgriLLM/docs/SUPABASE_SETUP.md)
- **Agriculture-Only Scope Policy**: [docs/SCOPE.md](file:///home/kali/Desktop/projects/AgriLLM/docs/SCOPE.md)
- **Plant-Vision Pipeline & Retraining**: [docs/VISION_PIPELINE.md](file:///home/kali/Desktop/projects/AgriLLM/docs/VISION_PIPELINE.md)

## Optional Malware Scanning (ClamAV)
Set `AGRILLM_CLAMAV_ENABLED=1` (with `AGRILLM_CLAMAV_HOST=127.0.0.1`, `AGRILLM_CLAMAV_PORT=3310`) and install `clamd` + `clamav-daemon` to scan every uploaded photo/PDF/DOCX before processing.

## Testing

```bash
PYTHONPATH=src .venv/bin/python -m pytest tests/ -q
cd web && npx tsc --noEmit && npm run lint
```
