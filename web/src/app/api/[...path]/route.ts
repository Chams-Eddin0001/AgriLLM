import { NextRequest } from "next/server";
import { createServerSupabase, isSupabaseServerEnvSet } from "@/lib/supabase/server";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";

const BACKEND_URL = (process.env.AGRILLM_API_URL || "http://127.0.0.1:8001").replace(/\/$/, "");
const API_KEY = process.env.AGRILLM_API_KEY || "";

async function proxyRequest(req: NextRequest, context: { params: Promise<{ path: string[] }> }) {
  const { path } = await context.params;
  const targetPath = path.join("/");
  const search = req.nextUrl.search || "";
  const url = `${BACKEND_URL}/api/${targetPath}${search}`;

  const headers = new Headers();
  const contentType = req.headers.get("content-type");
  if (contentType) headers.set("content-type", contentType);
  const cookie = req.headers.get("cookie");
  if (cookie) headers.set("cookie", cookie);
  const csrf = req.headers.get("x-csrf-token");
  if (csrf) headers.set("x-csrf-token", csrf);
  if (API_KEY) headers.set("x-api-key", API_KEY);

  // Inject verified Supabase session access_token server-side (never expose service_role to browser)
  if (isSupabaseServerEnvSet()) {
    try {
      const supabase = await createServerSupabase();
      const {
        data: { session },
      } = await supabase.auth.getSession();
      if (session?.access_token) {
        headers.set("authorization", `Bearer ${session.access_token}`);
      }
    } catch {
      // Ignore if session lookup fails
    }
  }

  const method = req.method.toUpperCase();
  const hasBody = !["GET", "HEAD"].includes(method);

  const upstream = await fetch(url, {
    method,
    headers,
    body: hasBody ? req.body : undefined,
    // @ts-expect-error Node fetch supports duplex for streaming request bodies
    duplex: hasBody ? "half" : undefined,
    signal: req.signal,
  });

  const respHeaders = new Headers();
  const upType = upstream.headers.get("content-type");
  if (upType) respHeaders.set("content-type", upType);
  const upDisp = upstream.headers.get("content-disposition");
  if (upDisp) respHeaders.set("content-disposition", upDisp);
  const setCookie = upstream.headers.get("set-cookie");
  if (setCookie) respHeaders.set("set-cookie", setCookie);

  if (upType?.includes("text/event-stream")) {
    respHeaders.set("cache-control", "no-cache, no-transform");
    respHeaders.set("connection", "keep-alive");
  }

  return new Response(upstream.body, {
    status: upstream.status,
    headers: respHeaders,
  });
}

export async function GET(req: NextRequest, ctx: { params: Promise<{ path: string[] }> }) {
  return proxyRequest(req, ctx);
}
export async function POST(req: NextRequest, ctx: { params: Promise<{ path: string[] }> }) {
  return proxyRequest(req, ctx);
}
export async function PATCH(req: NextRequest, ctx: { params: Promise<{ path: string[] }> }) {
  return proxyRequest(req, ctx);
}
export async function DELETE(req: NextRequest, ctx: { params: Promise<{ path: string[] }> }) {
  return proxyRequest(req, ctx);
}
