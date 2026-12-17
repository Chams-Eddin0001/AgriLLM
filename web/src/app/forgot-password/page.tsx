"use client";

import React, { useState } from "react";
import Link from "next/link";
import { Loader2 } from "lucide-react";
import { createClient, isSupabaseEnvSet } from "@/lib/supabase/client";
import { CaptchaWidget } from "@/components/CaptchaWidget";

export default function ForgotPasswordPage() {
  const [email, setEmail] = useState("");
  const [captchaToken, setCaptchaToken] = useState("");
  const [loading, setLoading] = useState(false);
  const [message, setMessage] = useState("");

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setMessage("");
    if (!isSupabaseEnvSet()) {
      setMessage("Supabase is not configured yet.");
      return;
    }
    setLoading(true);
    try {
      const supabase = createClient();
      await supabase.auth.resetPasswordForEmail(email.trim(), {
        redirectTo: `${window.location.origin}/reset-password`,
        captchaToken: captchaToken || undefined,
      });
    } finally {
      setLoading(false);
      // Always show a generic message (no user enumeration)
      setMessage("If an account matches that email, a password reset link has been sent.");
    }
  };

  return (
    <main className="min-h-dvh flex items-center justify-center bg-[var(--bg)] text-[var(--text)] p-4">
      <div className="w-full max-w-md rounded-2xl border border-[var(--border)] bg-[var(--surface)] p-6 space-y-5 shadow-sm">
        <h1 className="text-xl font-bold text-center">Forgot Password</h1>
        {message && (
          <div role="status" className="rounded-lg border border-green-500/40 bg-green-500/10 p-3 text-xs">
            {message}
          </div>
        )}
        <form onSubmit={handleSubmit} className="space-y-4">
          <div>
            <label htmlFor="fp-email" className="block text-xs font-medium mb-1">
              Email
            </label>
            <input
              id="fp-email"
              type="email"
              required
              value={email}
              onChange={(e) => setEmail(e.target.value)}
              className="w-full rounded-lg border border-[var(--border)] bg-[var(--bg)] px-3 py-2 text-sm outline-none focus:border-[var(--accent)]"
            />
          </div>
          <CaptchaWidget onToken={setCaptchaToken} />
          <button
            type="submit"
            disabled={loading}
            className="w-full inline-flex items-center justify-center gap-2 rounded-lg bg-[var(--accent)] px-4 py-2.5 text-sm font-medium text-white disabled:opacity-50"
          >
            {loading && <Loader2 className="h-4 w-4 animate-spin" />}
            <span>Send reset link</span>
          </button>
        </form>
        <div className="text-center text-xs">
          <Link href="/login" className="text-[var(--accent)] hover:underline">
            Back to Sign in
          </Link>
        </div>
      </div>
    </main>
  );
}
