"use client";

import React, { useEffect, useState } from "react";
import Link from "next/link";
import { ArrowLeft, Brain, Download, LogOut, Plus, Trash2, UserCheck } from "lucide-react";
import { apiFetch, setCsrfToken } from "@/lib/api";
import type { UILang, UserProfile } from "@/lib/types";

interface MemoryItem {
  id: string;
  category: string;
  key: string;
  value: string;
}

export default function SettingsPage() {
  const [user, setUser] = useState<UserProfile | null>(null);
  const [mode, setMode] = useState<"login" | "register">("login");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [displayName, setDisplayName] = useState("");
  const [status, setStatus] = useState("");
  const [error, setError] = useState("");
  const [memoryEnabled, setMemoryEnabled] = useState(true);
  const [memoryItems, setMemoryItems] = useState<MemoryItem[]>([]);
  const [newCat, setNewCat] = useState("governorate");
  const [newVal, setNewVal] = useState("");

  const loadMemory = async () => {
    const res = await apiFetch("/api/memory");
    if (res.ok) {
      const data = await res.json();
      setMemoryEnabled(Boolean(data.memory_enabled));
      setMemoryItems(data.items || []);
    }
  };

  const loadMe = async () => {
    const res = await apiFetch("/api/auth/me");
    if (res.ok) {
      const data = await res.json();
      setUser(data.user);
      if (data.csrf_token) setCsrfToken(data.csrf_token);
    }
    await loadMemory();
  };

  useEffect(() => {
    loadMe();
  }, []);

  const handleAuth = async (e: React.FormEvent) => {
    e.preventDefault();
    setError("");
    setStatus("");
    const endpoint = mode === "register" ? "/api/auth/register" : "/api/auth/login";
    const payload =
      mode === "register"
        ? { email, password, display_name: displayName || email.split("@")[0], ui_lang: "ar" }
        : { email, password };
    const res = await apiFetch(endpoint, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await res.json();
    if (!res.ok) {
      setError(data.detail || "Authentication failed");
      return;
    }
    setCsrfToken(data.csrf_token || "");
    setUser(data.user);
    setPassword("");
    setStatus(mode === "register" ? "Account created." : "Signed in.");
  };

  const handleLogout = async () => {
    await apiFetch("/api/auth/logout", { method: "POST" });
    setCsrfToken("");
    await loadMe();
    setStatus("Signed out.");
  };

  const updatePref = async (patch: Partial<{ ui_lang: UILang; theme: "light" | "dark" }>) => {
    const res = await apiFetch("/api/settings", {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(patch),
    });
    if (res.ok) {
      const data = await res.json();
      setUser(data.user);
      if (patch.ui_lang) localStorage.setItem("agrillm_lang", patch.ui_lang);
      if (patch.theme) {
        localStorage.setItem("agrillm_theme", patch.theme);
        document.documentElement.classList.toggle("dark", patch.theme === "dark");
      }
      setStatus("Preferences saved.");
    }
  };

  const handleDeleteAccount = async () => {
    if (!confirm("Delete your account and all conversations, files, and memory permanently?")) return;
    const res = await apiFetch("/api/auth/account", { method: "DELETE" });
    if (res.ok) {
      setCsrfToken("");
      await loadMe();
      setStatus("Account and all user data deleted.");
    }
  };

  const toggleMemoryGlobal = async () => {
    const next = !memoryEnabled;
    const res = await apiFetch("/api/settings", {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ memory_enabled: next }),
    });
    if (res.ok) {
      setMemoryEnabled(next);
      setStatus(next ? "Memory enabled." : "Memory disabled.");
    }
  };

  const addMemoryItem = async (e: React.FormEvent) => {
    e.preventDefault();
    setError("");
    if (!newVal.trim()) return;
    const res = await apiFetch("/api/memory", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ category: newCat, key: newCat, value: newVal.trim() }),
    });
    const data = await res.json();
    if (!res.ok) {
      setError(data.detail || "Could not save memory item");
      return;
    }
    setNewVal("");
    await loadMemory();
  };

  const deleteMemoryItem = async (id: string) => {
    await apiFetch(`/api/memory/${id}`, { method: "DELETE" });
    await loadMemory();
  };

  const forgetEverything = async () => {
    if (!confirm("Forget all saved memory items?")) return;
    await apiFetch("/api/memory", { method: "DELETE" });
    await loadMemory();
    setStatus("All memory items cleared.");
  };

  return (
    <div className="min-h-dvh bg-[var(--bg)] text-[var(--text)] p-4 md:p-8">
      <div className="mx-auto max-w-2xl space-y-6">
        <div className="flex items-center justify-between">
          <Link
            href="/"
            className="inline-flex items-center gap-2 rounded-lg border border-[var(--border)] bg-[var(--surface)] px-3 py-1.5 text-sm hover:bg-[var(--surface-2)]"
          >
            <ArrowLeft className="h-4 w-4" />
            <span>Back to Chat</span>
          </Link>
          <h1 className="text-lg font-bold">Settings & Privacy</h1>
        </div>

        {status && (
          <div className="rounded-lg border border-green-500/40 bg-green-500/10 px-3 py-2 text-xs text-green-700 dark:text-green-300">
            {status}
          </div>
        )}
        {error && (
          <div className="rounded-lg border border-red-500/40 bg-red-500/10 px-3 py-2 text-xs text-red-700 dark:text-red-300">
            {error}
          </div>
        )}

        {/* Account Section */}
        <section className="rounded-2xl border border-[var(--border)] bg-[var(--surface)] p-5 space-y-4">
          <h2 className="text-sm font-semibold">Account</h2>
          {user && !user.is_guest ? (
            <div className="space-y-4">
              <div className="flex items-center justify-between">
                <div className="flex items-center gap-2">
                  <UserCheck className="h-5 w-5 text-[var(--accent)]" />
                  <div>
                    <div className="text-sm font-medium">{user.display_name}</div>
                    <div className="text-xs text-[var(--text-muted)]">{user.email}</div>
                  </div>
                </div>
                <button
                  type="button"
                  onClick={handleLogout}
                  className="inline-flex items-center gap-1.5 rounded-lg border border-[var(--border)] px-3 py-1.5 text-xs hover:bg-[var(--surface-2)]"
                >
                  <LogOut className="h-3.5 w-3.5" />
                  <span>Sign out</span>
                </button>
              </div>

              <div className="flex flex-wrap gap-2 pt-2 border-t border-[var(--border)]">
                <button
                  type="button"
                  onClick={() => window.location.assign("/api/auth/export")}
                  className="inline-flex items-center gap-1.5 rounded-lg border border-[var(--border)] px-3 py-1.5 text-xs hover:bg-[var(--surface-2)]"
                >
                  <Download className="h-3.5 w-3.5" />
                  <span>Export my data (JSON)</span>
                </button>
                <button
                  type="button"
                  onClick={handleDeleteAccount}
                  className="inline-flex items-center gap-1.5 rounded-lg border border-red-500/40 px-3 py-1.5 text-xs text-red-600 hover:bg-red-500/10"
                >
                  <Trash2 className="h-3.5 w-3.5" />
                  <span>Delete my account & data</span>
                </button>
              </div>
            </div>
          ) : (
            <form onSubmit={handleAuth} className="space-y-3">
              <div className="flex gap-2 text-xs">
                <button
                  type="button"
                  onClick={() => setMode("login")}
                  className={`rounded-lg px-3 py-1.5 font-medium ${
                    mode === "login" ? "bg-[var(--accent)] text-white" : "bg-[var(--surface-2)]"
                  }`}
                >
                  Sign in
                </button>
                <button
                  type="button"
                  onClick={() => setMode("register")}
                  className={`rounded-lg px-3 py-1.5 font-medium ${
                    mode === "register" ? "bg-[var(--accent)] text-white" : "bg-[var(--surface-2)]"
                  }`}
                >
                  Create local account
                </button>
              </div>
              {mode === "register" && (
                <input
                  type="text"
                  value={displayName}
                  onChange={(e) => setDisplayName(e.target.value)}
                  placeholder="Display name"
                  required
                  className="w-full rounded-lg border border-[var(--border)] bg-[var(--bg)] px-3 py-2 text-sm outline-none"
                />
              )}
              <input
                type="email"
                value={email}
                onChange={(e) => setEmail(e.target.value)}
                placeholder="Email"
                required
                className="w-full rounded-lg border border-[var(--border)] bg-[var(--bg)] px-3 py-2 text-sm outline-none"
              />
              <input
                type="password"
                value={password}
                onChange={(e) => setPassword(e.target.value)}
                placeholder="Password (min 8 chars)"
                minLength={8}
                required
                className="w-full rounded-lg border border-[var(--border)] bg-[var(--bg)] px-3 py-2 text-sm outline-none"
              />
              <button
                type="submit"
                className="rounded-lg bg-[var(--accent)] px-4 py-2 text-xs font-medium text-white hover:bg-[var(--accent-hover)]"
              >
                {mode === "register" ? "Create account" : "Sign in"}
              </button>
            </form>
          )}
        </section>

        {/* Preferences */}
        <section className="rounded-2xl border border-[var(--border)] bg-[var(--surface)] p-5 space-y-3">
          <h2 className="text-sm font-semibold">Preferences</h2>
          <div className="flex flex-wrap items-center gap-3 text-xs">
            <span className="text-[var(--text-muted)]">UI Language:</span>
            {(["ar", "fr", "en"] as UILang[]).map((l) => (
              <button
                key={l}
                type="button"
                onClick={() => updatePref({ ui_lang: l })}
                className={`rounded-lg border px-3 py-1 uppercase ${
                  user?.ui_lang === l
                    ? "border-[var(--accent)] bg-[var(--accent)] text-white"
                    : "border-[var(--border)]"
                }`}
              >
                {l}
              </button>
            ))}
          </div>
          <div className="flex flex-wrap items-center gap-3 text-xs">
            <span className="text-[var(--text-muted)]">Theme:</span>
            {(["light", "dark"] as const).map((th) => (
              <button
                key={th}
                type="button"
                onClick={() => updatePref({ theme: th })}
                className={`rounded-lg border px-3 py-1 capitalize ${
                  user?.theme === th
                    ? "border-[var(--accent)] bg-[var(--accent)] text-white"
                    : "border-[var(--border)]"
                }`}
              >
                {th}
              </button>
            ))}
          </div>
        </section>

        {/* Memory */}
        <section className="rounded-2xl border border-[var(--border)] bg-[var(--surface)] p-5 space-y-4">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-2">
              <Brain className="h-4 w-4 text-[var(--accent)]" />
              <h2 className="text-sm font-semibold">Farm Memory</h2>
            </div>
            <div className="flex items-center gap-2">
              <button
                type="button"
                onClick={toggleMemoryGlobal}
                className={`rounded-lg px-3 py-1 text-xs font-medium ${
                  memoryEnabled ? "bg-[var(--accent)] text-white" : "bg-[var(--surface-2)]"
                }`}
              >
                {memoryEnabled ? "Memory: ON" : "Memory: OFF"}
              </button>
              <button
                type="button"
                onClick={forgetEverything}
                className="rounded-lg border border-red-500/40 px-2.5 py-1 text-xs text-red-600 hover:bg-red-500/10"
              >
                Forget everything
              </button>
            </div>
          </div>

          <p className="text-xs text-[var(--text-muted)]">
            Nothing is saved silently. Sensitive data (passwords, IDs, phone numbers, precise GPS) is blocked.
          </p>

          <form onSubmit={addMemoryItem} className="flex flex-wrap gap-2">
            <select
              value={newCat}
              onChange={(e) => setNewCat(e.target.value)}
              className="rounded-lg border border-[var(--border)] bg-[var(--bg)] px-2.5 py-1.5 text-xs"
            >
              <option value="governorate">Governorate</option>
              <option value="crops">Crops</option>
              <option value="farm_area">Farm area</option>
              <option value="irrigation">Irrigation</option>
              <option value="soil">Soil</option>
              <option value="language">Language</option>
              <option value="notes">Notes</option>
            </select>
            <input
              type="text"
              value={newVal}
              onChange={(e) => setNewVal(e.target.value)}
              placeholder="e.g. Kairouan, olive & tomato, drip"
              className="flex-1 min-w-[180px] rounded-lg border border-[var(--border)] bg-[var(--bg)] px-3 py-1.5 text-xs outline-none"
            />
            <button
              type="submit"
              className="inline-flex items-center gap-1 rounded-lg bg-[var(--accent)] px-3 py-1.5 text-xs font-medium text-white"
            >
              <Plus className="h-3.5 w-3.5" />
              <span>Save</span>
            </button>
          </form>

          {memoryItems.length === 0 ? (
            <div className="text-xs text-[var(--text-muted)]">No saved memory items yet.</div>
          ) : (
            <div className="space-y-2">
              {memoryItems.map((it) => (
                <div
                  key={it.id}
                  className="flex items-center justify-between rounded-lg border border-[var(--border)] bg-[var(--bg)] px-3 py-2 text-xs"
                >
                  <div>
                    <span className="font-semibold uppercase text-[10px] text-[var(--accent)] me-2">
                      {it.category}
                    </span>
                    <span>{it.value}</span>
                  </div>
                  <button
                    type="button"
                    onClick={() => deleteMemoryItem(it.id)}
                    className="text-[var(--text-muted)] hover:text-red-500"
                  >
                    <Trash2 className="h-3.5 w-3.5" />
                  </button>
                </div>
              ))}
            </div>
          )}
        </section>
      </div>
    </div>
  );
}
