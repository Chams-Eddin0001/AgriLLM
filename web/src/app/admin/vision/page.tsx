"use client";

import React, { useEffect, useState } from "react";
import Link from "next/link";
import { ArrowLeft, Check, X } from "lucide-react";
import { apiFetch } from "@/lib/api";

interface VisionSubmission {
  id: string;
  user_id: string;
  image_path: string;
  model_version: string;
  predicted_label: string | null;
  confidence: number;
  user_label: string | null;
  consent_to_train: boolean | number;
  review_status: string;
  created_at: string;
}

export default function AdminVisionReviewPage() {
  const [items, setItems] = useState<VisionSubmission[]>([]);
  const [statusFilter, setStatusFilter] = useState("pending");
  const [error, setError] = useState("");
  const [labelEdits, setLabelEdits] = useState<Record<string, string>>({});

  const load = async (st: string) => {
    setError("");
    const res = await apiFetch(`/api/admin/vision/submissions?status=${encodeURIComponent(st)}`);
    if (!res.ok) {
      setError(res.status === 403 ? "Admin access required (admin_users table)." : "Failed to load queue.");
      setItems([]);
      return;
    }
    const data = await res.json();
    setItems(data.submissions || []);
  };

  useEffect(() => {
    load(statusFilter);
  }, [statusFilter]);

  const decide = async (id: string, reviewStatus: "verified" | "rejected") => {
    const res = await apiFetch(`/api/admin/vision/submissions/${id}`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        review_status: reviewStatus,
        user_label: labelEdits[id] !== undefined ? labelEdits[id] : undefined,
      }),
    });
    if (res.ok) {
      load(statusFilter);
    }
  };

  return (
    <main className="min-h-dvh bg-[var(--bg)] text-[var(--text)] p-4 md:p-8">
      <div className="mx-auto max-w-4xl space-y-6">
        <div className="flex items-center justify-between">
          <Link
            href="/"
            className="inline-flex items-center gap-2 rounded-lg border border-[var(--border)] bg-[var(--surface)] px-3 py-1.5 text-sm"
          >
            <ArrowLeft className="h-4 w-4" />
            <span>Back to Chat</span>
          </Link>
          <h1 className="text-lg font-bold">Admin: Plant-Vision Review Queue</h1>
          <select
            value={statusFilter}
            onChange={(e) => setStatusFilter(e.target.value)}
            className="rounded-lg border border-[var(--border)] bg-[var(--surface)] px-2.5 py-1.5 text-xs"
          >
            <option value="pending">Pending (Active Learning)</option>
            <option value="verified">Verified</option>
            <option value="rejected">Rejected</option>
            <option value="all">All</option>
          </select>
        </div>

        {error && (
          <div role="alert" className="rounded-lg border border-red-500/40 bg-red-500/10 p-3 text-xs text-red-700 dark:text-red-300">
            {error}
          </div>
        )}

        {items.length === 0 && !error ? (
          <div className="rounded-2xl border border-[var(--border)] bg-[var(--surface)] p-6 text-center text-sm text-[var(--text-muted)]">
            No submissions in this queue.
          </div>
        ) : (
          <div className="space-y-3">
            {items.map((it) => (
              <div
                key={it.id}
                className="rounded-2xl border border-[var(--border)] bg-[var(--surface)] p-4 text-xs space-y-2"
              >
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <span className="font-mono text-[11px]">{it.id}</span>
                  <span className="rounded-full bg-[var(--surface-2)] px-2 py-0.5 uppercase">
                    {it.review_status} • conf {(it.confidence * 100).toFixed(1)}%
                  </span>
                </div>
                <div className="grid gap-2 sm:grid-cols-2">
                  <div>
                    <strong>Predicted:</strong> {it.predicted_label || "none"} ({it.model_version})
                  </div>
                  <div>
                    <strong>User label:</strong> {it.user_label || "—"}
                  </div>
                </div>
                <div className="flex flex-wrap items-center gap-2 pt-1">
                  <input
                    type="text"
                    placeholder="Verified label override..."
                    value={labelEdits[it.id] ?? it.user_label ?? it.predicted_label ?? ""}
                    onChange={(e) => setLabelEdits((p) => ({ ...p, [it.id]: e.target.value }))}
                    className="flex-1 min-w-[180px] rounded-lg border border-[var(--border)] bg-[var(--bg)] px-2.5 py-1.5 text-xs"
                  />
                  <button
                    type="button"
                    onClick={() => decide(it.id, "verified")}
                    className="inline-flex items-center gap-1 rounded-lg bg-green-700 px-3 py-1.5 text-xs text-white"
                  >
                    <Check className="h-3.5 w-3.5" /> Verify
                  </button>
                  <button
                    type="button"
                    onClick={() => decide(it.id, "rejected")}
                    className="inline-flex items-center gap-1 rounded-lg bg-red-600 px-3 py-1.5 text-xs text-white"
                  >
                    <X className="h-3.5 w-3.5" /> Reject
                  </button>
                </div>
              </div>
            ))}
          </div>
        )}
      </div>
    </main>
  );
}
