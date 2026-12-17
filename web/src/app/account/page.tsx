"use client";

import React, { useEffect, useState } from "react";
import Link from "next/link";
import { useRouter } from "next/navigation";
import { ArrowLeft, Download, LogOut, Shield, Trash2 } from "lucide-react";
import { apiFetch } from "@/lib/api";
import { createClient, isSupabaseEnvSet } from "@/lib/supabase/client";
import type { UILang } from "@/lib/types";

export default function AccountPage() {
  const router = useRouter();
  const [displayName, setDisplayName] = useState("");
  const [language, setLanguage] = useState<UILang>("ar");
  const [governorate, setGovernorate] = useState("");
  const [newPassword, setNewPassword] = useState("");
  const [status, setStatus] = useState("");
  const [error, setError] = useState("");

  useEffect(() => {
    apiFetch("/api/auth/me")
      .then((r) => (r.ok ? r.json() : null))
      .then((d) => {
        if (d?.user) {
          setDisplayName(d.user.display_name || "");
          if (["ar", "fr", "en"].includes(d.user.ui_lang)) setLanguage(d.user.ui_lang);
          setGovernorate(d.user.governorate || "");
        }
      })
      .catch(() => {});
  }, []);

  const saveProfile = async (e: React.FormEvent) => {
    e.preventDefault();
    setStatus("");
    setError("");
    const res = await apiFetch("/api/settings", {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ display_name: displayName, ui_lang: language, governorate }),
    });
    if (!res.ok) {
      setError("Could not update profile.");
      return;
    }
    setStatus("Profile updated.");
  };

  const changePassword = async (e: React.FormEvent) => {
    e.preventDefault();
    setStatus("");
    setError("");
    if (newPassword.length < 10) {
      setError("Password must be at least 10 characters.");
      return;
    }
    if (!isSupabaseEnvSet()) {
      setError("Password change requires Supabase Auth.");
      return;
    }
    const supabase = createClient();
    const { error: err } = await supabase.auth.updateUser({ password: newPassword });
    if (err) {
      setError("Could not update password.");
      return;
    }
    setNewPassword("");
    setStatus("Password updated.");
  };

  const signOutAllDevices = async () => {
    if (isSupabaseEnvSet()) {
      const supabase = createClient();
      await supabase.auth.signOut({ scope: "global" });
    } else {
      await apiFetch("/api/auth/logout", { method: "POST" });
    }
    router.push("/login");
    router.refresh();
  };

  const deleteAccount = async () => {
    if (!confirm("Permanently delete your account, conversations, files, memory, and vision samples?")) return;
    const res = await apiFetch("/api/auth/account", { method: "DELETE" });
    if (res.ok) {
      if (isSupabaseEnvSet()) {
        await createClient().auth.signOut();
      }
      router.push("/login");
      router.refresh();
    } else {
      setError("Could not delete account.");
    }
  };

  return (
    <main className="min-h-dvh bg-[var(--bg)] text-[var(--text)] p-4 md:p-8">
      <div className="mx-auto max-w-2xl space-y-6">
        <div className="flex items-center justify-between">
          <Link
            href="/"
            className="inline-flex items-center gap-2 rounded-lg border border-[var(--border)] bg-[var(--surface)] px-3 py-1.5 text-sm hover:bg-[var(--surface-2)]"
          >
            <ArrowLeft className="h-4 w-4" />
            <span>Back to Chat</span>
          </Link>
          <h1 className="text-lg font-bold">Account & Security</h1>
        </div>

        {status && (
          <div role="status" className="rounded-lg border border-green-500/40 bg-green-500/10 p-3 text-xs text-green-700 dark:text-green-300">
            {status}
          </div>
        )}
        {error && (
          <div role="alert" className="rounded-lg border border-red-500/40 bg-red-500/10 p-3 text-xs text-red-700 dark:text-red-300">
            {error}
          </div>
        )}

        <form onSubmit={saveProfile} className="rounded-2xl border border-[var(--border)] bg-[var(--surface)] p-5 space-y-4">
          <h2 className="text-sm font-semibold">Profile</h2>
          <div>
            <label htmlFor="acc-name" className="block text-xs font-medium mb-1">Display name</label>
            <input
              id="acc-name"
              type="text"
              value={displayName}
              onChange={(e) => setDisplayName(e.target.value)}
              className="w-full rounded-lg border border-[var(--border)] bg-[var(--bg)] px-3 py-2 text-sm"
            />
          </div>
          <div className="grid gap-3 sm:grid-cols-2">
            <div>
              <label htmlFor="acc-lang" className="block text-xs font-medium mb-1">Language</label>
              <select
                id="acc-lang"
                value={language}
                onChange={(e) => setLanguage(e.target.value as UILang)}
                className="w-full rounded-lg border border-[var(--border)] bg-[var(--bg)] px-3 py-2 text-sm"
              >
                <option value="ar">العربية (Arabic)</option>
                <option value="fr">Français (French)</option>
                <option value="en">English</option>
              </select>
            </div>
            <div>
              <label htmlFor="acc-gov" className="block text-xs font-medium mb-1">Governorate (coarse only)</label>
              <input
                id="acc-gov"
                type="text"
                placeholder="e.g. Kairouan, Sfax"
                value={governorate}
                onChange={(e) => setGovernorate(e.target.value)}
                className="w-full rounded-lg border border-[var(--border)] bg-[var(--bg)] px-3 py-2 text-sm"
              />
            </div>
          </div>
          <button type="submit" className="rounded-lg bg-[var(--accent)] px-4 py-2 text-xs font-medium text-white">
            Save profile
          </button>
        </form>

        <form onSubmit={changePassword} className="rounded-2xl border border-[var(--border)] bg-[var(--surface)] p-5 space-y-3">
          <h2 className="text-sm font-semibold flex items-center gap-1.5">
            <Shield className="h-4 w-4 text-[var(--accent)]" /> Change Password
          </h2>
          <input
            type="password"
            minLength={10}
            value={newPassword}
            onChange={(e) => setNewPassword(e.target.value)}
            placeholder="New password (min 10 chars)"
            className="w-full rounded-lg border border-[var(--border)] bg-[var(--bg)] px-3 py-2 text-sm"
          />
          <button type="submit" className="rounded-lg border border-[var(--border)] px-4 py-2 text-xs font-medium hover:bg-[var(--surface-2)]">
            Update password
          </button>
        </form>

        <section className="rounded-2xl border border-[var(--border)] bg-[var(--surface)] p-5 space-y-3">
          <h2 className="text-sm font-semibold">Privacy & Sessions</h2>
          <div className="flex flex-wrap gap-2">
            <button
              type="button"
              onClick={() => window.location.assign("/api/auth/export")}
              className="inline-flex items-center gap-1.5 rounded-lg border border-[var(--border)] px-3 py-2 text-xs hover:bg-[var(--surface-2)]"
            >
              <Download className="h-3.5 w-3.5" /> Export my data
            </button>
            <button
              type="button"
              onClick={signOutAllDevices}
              className="inline-flex items-center gap-1.5 rounded-lg border border-[var(--border)] px-3 py-2 text-xs hover:bg-[var(--surface-2)]"
            >
              <LogOut className="h-3.5 w-3.5" /> Sign out of all devices
            </button>
            <button
              type="button"
              onClick={deleteAccount}
              className="inline-flex items-center gap-1.5 rounded-lg border border-red-500/40 px-3 py-2 text-xs text-red-600 hover:bg-red-500/10"
            >
              <Trash2 className="h-3.5 w-3.5" /> Delete my account & all data
            </button>
          </div>
        </section>
      </div>
    </main>
  );
}
