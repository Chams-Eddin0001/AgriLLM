import { NextResponse } from "next/server";
import { createServerSupabase, isSupabaseServerEnvSet } from "@/lib/supabase/server";

export async function GET(request: Request) {
  const { searchParams, origin } = new URL(request.url);
  const code = searchParams.get("code");
  const next = searchParams.get("next") || "/";

  if (code && isSupabaseServerEnvSet()) {
    const supabase = await createServerSupabase();
    const { data } = await supabase.auth.exchangeCodeForSession(code);
    if (data?.user) {
      const meta = (data.user.user_metadata || {}) as Record<string, string>;
      await supabase.from("profiles").upsert({
        id: data.user.id,
        display_name: meta.display_name || "",
        language: "ar",
        consent_version: meta.consent_version || "v1",
        consent_at: meta.consent_at || new Date().toISOString(),
      });
    }
  }

  return NextResponse.redirect(`${origin}${next.startsWith("/") ? next : "/"}`);
}
