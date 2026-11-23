# AgriLLM → AgriConnect integration

AgriLLM runs as a small Python HTTP service. AgriConnect (Next.js) calls it from
**server code only** (a route handler), so the API key never reaches the browser.

```
Browser ──► AgriConnect  /api/ai  (checks the user is logged in)
                │  x-api-key
                ▼
          AgriLLM  POST /generate   (FastAPI, 127.0.0.1:8001)
```

## 1. Run AgriLLM

```bash
cd AgriLLM && source .venv/bin/activate
pip install -r requirements.txt

export AGRILLM_CHECKPOINT=checkpoints/research/best.pt   # after training
export AGRILLM_API_KEY="$(python -c 'import secrets; print(secrets.token_urlsafe(32))')"
uvicorn agrillm.inference.server:app --host 127.0.0.1 --port 8001
```

Check: `curl localhost:8001/health` → `{"status":"ok","model_loaded":true}`.

## 2. AgriConnect env (`.env.local`)

```
AGRILLM_URL=http://127.0.0.1:8001
AGRILLM_API_KEY=<same key as above>
```

## 3. Route handler: `app/api/ai/route.ts`

Adapt the auth check to however AgriConnect already gets the Supabase user
(see `utils/supabase/server.ts`).

```ts
import { NextResponse } from "next/server";
import { createClient } from "@/utils/supabase/server";

export async function POST(req: Request) {
  const supabase = await createClient();            // match the existing helper's signature
  const { data: { user } } = await supabase.auth.getUser();
  if (!user) return NextResponse.json({ error: "Unauthorized" }, { status: 401 });

  const { prompt, lang } = await req.json();
  if (typeof prompt !== "string" || !prompt.trim() || prompt.length > 2000) {
    return NextResponse.json({ error: "Invalid prompt" }, { status: 400 });
  }

  const res = await fetch(`${process.env.AGRILLM_URL}/generate`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      "x-api-key": process.env.AGRILLM_API_KEY ?? "",
    },
    body: JSON.stringify({ prompt, lang: lang ?? null, max_new_tokens: 120 }),
    signal: AbortSignal.timeout(30_000),
  }).catch(() => null);

  if (!res || !res.ok) {
    return NextResponse.json({ error: "AI service unavailable" }, { status: 503 });
  }
  return NextResponse.json(await res.json());     // { text, disclaimer, ... }
}
```

Always show the returned `disclaimer` next to the answer in the UI.

## 4. Deployment note

AgriConnect on Vercel cannot reach `127.0.0.1`. For production, host AgriLLM on a
small VPS (CPU is fine for a model this size) behind HTTPS, and keep the API key.

## 5. What the model can and can't do today

- It is a **base language model**: it continues text. It does not reliably answer
  questions until it is fine-tuned on Q&A data.
- Quality depends entirely on training data volume. The 20 seed documents are only a
  pipeline test. See `docs/ROADMAP.md`.
- Never present pesticide/fertilizer dosages from it as advice without expert review.
