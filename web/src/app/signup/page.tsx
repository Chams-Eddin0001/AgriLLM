"use client";

import React, { useMemo, useState } from "react";
import Link from "next/link";
import { Eye, EyeOff, Loader2 } from "lucide-react";
import { createClient, isSupabaseEnvSet } from "@/lib/supabase/client";
import { CaptchaWidget } from "@/components/CaptchaWidget";

const CONSENT_VERSION = "v1";

function passwordStrength(pw: string): { label: string; ok: boolean } {
  if (pw.length < 10) return { label: "Use at least 10 characters", ok: false };
  const classes = [/[a-z]/, /[A-Z]/, /\d/, /[^A-Za-z0-9]/].filter((r) => r.test(pw)).length;
  if (classes < 3) return { label: "Mix uppercase, lowercase, numbers, or symbols", ok: false };
  return { label: "Strong password", ok: true };
}

export default function SignupPage() {
  const [displayName, setDisplayName] = useState("");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [showPw, setShowPw] = useState(false);
  const [acceptedTerms, setAcceptedTerms] = useState(false);
  const [captchaToken, setCaptchaToken] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [success, setSuccess] = useState("");

  const strength = useMemo(() => passwordStrength(password), [password]);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setError("");
    setSuccess("");
    if (!acceptedTerms) {
      setError("You must accept the Terms of Service and Privacy Policy.");
      return;
    }
    if (!strength.ok) {
      setError(strength.label);
      return;
    }
    if (!isSupabaseEnvSet()) {
      setError("Supabase is not configured yet. See docs/SUPABASE_SETUP.md.");
      return;
    }
    if (process.env.NEXT_PUBLIC_TURNSTILE_SITE_KEY && !captchaToken) {
      setError("Please wait for the CAPTCHA verification to complete.");
      return;
    }
    setLoading(true);
    try {
      const supabase = createClient();
      const { error: signErr } = await supabase.auth.signUp({
        email: email.trim(),
        password,
        options: {
          emailRedirectTo: `${window.location.origin}/auth/callback`,
          captchaToken: captchaToken || undefined,
          data: {
            display_name: displayName.trim(),
            consent_version: CONSENT_VERSION,
            consent_at: new Date().toISOString(),
          },
        },
      });
      if (signErr) {
        const msg = (signErr.message || "").toLowerCase();
        console.error("Supabase signup error:", signErr.status, signErr.message);
        if (msg.includes("captcha")) {
          setError("CAPTCHA verification failed. Please refresh and complete the Turnstile check.");
        } else if (msg.includes("rate limit") || signErr.status === 429) {
          setError("Too many signup attempts. Please wait a few minutes and try again.");
        } else if (msg.includes("sending confirmation") || msg.includes("smtp") || msg.includes("mail")) {
          setError("Could not send confirmation email. Check Supabase SMTP settings.");
        } else if (msg.includes("weak") || msg.includes("pwned") || msg.includes("leaked")) {
          setError("Password is too weak or found in known breaches. Choose a stronger password.");
        } else {
          // Generic message to prevent user enumeration
          setError("Could not complete signup. Please check your details and try again.");
        }
        return;
      }
      setSuccess(
        "Check your email for a confirmation link. If this email is eligible, your confirmation link has been sent."
      );
    } finally {
      setLoading(false);
    }
  };

  return (
    <main className="min-h-dvh flex items-center justify-center bg-[var(--bg)] text-[var(--text)] p-4">
      <div className="w-full max-w-md rounded-2xl border border-[var(--border)] bg-[var(--surface)] p-6 space-y-5 shadow-sm">
        <div className="text-center space-y-1">
          <div className="text-2xl">🌱</div>
          <h1 className="text-xl font-bold">Create AgriLLM Account</h1>
          <p className="text-xs text-[var(--text-muted)]">Email + password only (no phone OTP)</p>
        </div>

        {error && (
          <div role="alert" className="rounded-lg border border-red-500/40 bg-red-500/10 p-3 text-xs text-red-700 dark:text-red-300">
            {error}
          </div>
        )}
        {success && (
          <div role="status" className="rounded-lg border border-green-500/40 bg-green-500/10 p-3 text-xs text-green-700 dark:text-green-300">
            {success}
          </div>
        )}

        <form onSubmit={handleSubmit} className="space-y-4">
          <div>
            <label htmlFor="signup-name" className="block text-xs font-medium mb-1">
              Display name
            </label>
            <input
              id="signup-name"
              type="text"
              required
              maxLength={80}
              value={displayName}
              onChange={(e) => setDisplayName(e.target.value)}
              className="w-full rounded-lg border border-[var(--border)] bg-[var(--bg)] px-3 py-2 text-sm outline-none focus:border-[var(--accent)]"
            />
          </div>

          <div>
            <label htmlFor="signup-email" className="block text-xs font-medium mb-1">
              Email
            </label>
            <input
              id="signup-email"
              type="email"
              autoComplete="email"
              required
              value={email}
              onChange={(e) => setEmail(e.target.value)}
              className="w-full rounded-lg border border-[var(--border)] bg-[var(--bg)] px-3 py-2 text-sm outline-none focus:border-[var(--accent)]"
            />
          </div>

          <div>
            <label htmlFor="signup-password" className="block text-xs font-medium mb-1">
              Password
            </label>
            <div className="relative">
              <input
                id="signup-password"
                type={showPw ? "text" : "password"}
                autoComplete="new-password"
                required
                minLength={10}
                value={password}
                onChange={(e) => setPassword(e.target.value)}
                className="w-full rounded-lg border border-[var(--border)] bg-[var(--bg)] px-3 py-2 pe-10 text-sm outline-none focus:border-[var(--accent)]"
              />
              <button
                type="button"
                onClick={() => setShowPw((s) => !s)}
                aria-label={showPw ? "Hide password" : "Show password"}
                className="absolute inset-y-0 end-2 flex items-center text-[var(--text-muted)]"
              >
                {showPw ? <EyeOff className="h-4 w-4" /> : <Eye className="h-4 w-4" />}
              </button>
            </div>
            <p className={`mt-1 text-[11px] ${strength.ok ? "text-green-600" : "text-[var(--text-muted)]"}`}>
              {strength.label}
            </p>
          </div>

          <label className="flex items-start gap-2 text-xs cursor-pointer">
            <input
              type="checkbox"
              checked={acceptedTerms}
              onChange={(e) => setAcceptedTerms(e.target.checked)}
              required
              className="mt-0.5 accent-[var(--accent)]"
            />
            <span>
              I accept the AgriLLM Terms of Service and Privacy Policy (consent {CONSENT_VERSION}).
            </span>
          </label>

          <CaptchaWidget onToken={setCaptchaToken} />

          <button
            type="submit"
            disabled={loading}
            className="w-full inline-flex items-center justify-center gap-2 rounded-lg bg-[var(--accent)] px-4 py-2.5 text-sm font-medium text-white hover:bg-[var(--accent-hover)] disabled:opacity-50"
          >
            {loading && <Loader2 className="h-4 w-4 animate-spin" />}
            <span>Create account</span>
          </button>
        </form>

        <div className="text-center text-xs text-[var(--text-muted)] pt-2 border-t border-[var(--border)]">
          Already have an account?{" "}
          <Link href="/login" className="text-[var(--accent)] hover:underline">
            Sign in
          </Link>
        </div>
      </div>
    </main>
  );
}
