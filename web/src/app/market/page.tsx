"use client";

import React, { useEffect, useState } from "react";
import Link from "next/link";
import { ArrowLeft, ExternalLink, RefreshCw, TrendingDown, TrendingUp, AlertTriangle } from "lucide-react";
import { apiFetch } from "@/lib/api";

interface ImpactAssessment {
  expected_pressure: string;
  horizon: string;
  confidence: string;
  evidence_links: string[];
  assumptions: string[];
  what_would_change_view: string;
  disclaimer: string;
}

interface MarketEvent {
  id: string;
  crop: string;
  event_type: string;
  quantity: number | null;
  unit: string | null;
  direction: string;
  event_date: string | null;
  region: string | null;
  title: string;
  summary: string;
  source_url: string;
  source_domain: string;
  confidence: string;
  impact: ImpactAssessment;
  fetched_at: string;
}

export default function MarketRadarPage() {
  const [events, setEvents] = useState<MarketEvent[]>([]);
  const [myCrops, setMyCrops] = useState<string[]>([]);
  const [cropFilter, setCropFilter] = useState("");
  const [directionFilter, setDirectionFilter] = useState("");
  const [onlyMyCrops, setOnlyMyCrops] = useState(false);
  const [loading, setLoading] = useState(false);
  const [refreshing, setRefreshing] = useState(false);

  const loadEvents = async () => {
    setLoading(true);
    try {
      const params = new URLSearchParams();
      if (cropFilter) params.set("crop", cropFilter);
      if (directionFilter) params.set("direction", directionFilter);
      if (onlyMyCrops) params.set("my_crops", "true");
      const res = await apiFetch(`/api/market/events?${params.toString()}`);
      if (res.ok) {
        const data = await res.json();
        setEvents(data.events || []);
        setMyCrops(data.my_crops || []);
      }
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadEvents();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [cropFilter, directionFilter, onlyMyCrops]);

  const handleRefresh = async () => {
    setRefreshing(true);
    try {
      await apiFetch("/api/market/refresh", { method: "POST" });
      await loadEvents();
    } finally {
      setRefreshing(false);
    }
  };

  return (
    <div className="min-h-dvh bg-[var(--bg)] text-[var(--text)] p-4 md:p-8">
      <div className="mx-auto max-w-4xl space-y-6">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <Link
            href="/"
            className="inline-flex items-center gap-2 rounded-lg border border-[var(--border)] bg-[var(--surface)] px-3 py-1.5 text-sm hover:bg-[var(--surface-2)]"
          >
            <ArrowLeft className="h-4 w-4" />
            <span>Back to Chat</span>
          </Link>
          <h1 className="text-lg font-bold">Market Radar — Tunisia Agriculture</h1>
          <button
            type="button"
            disabled={refreshing}
            onClick={handleRefresh}
            className="inline-flex items-center gap-1.5 rounded-lg bg-[var(--accent)] px-3 py-1.5 text-xs font-medium text-white hover:bg-[var(--accent-hover)] disabled:opacity-50"
          >
            <RefreshCw className={`h-3.5 w-3.5 ${refreshing ? "animate-spin" : ""}`} />
            <span>{refreshing ? "Scanning..." : "Refresh Radar"}</span>
          </button>
        </div>

        {/* Filters */}
        <div className="flex flex-wrap items-center gap-2 rounded-2xl border border-[var(--border)] bg-[var(--surface)] p-3 text-xs">
          <select
            value={cropFilter}
            onChange={(e) => setCropFilter(e.target.value)}
            className="rounded-lg border border-[var(--border)] bg-[var(--bg)] px-2.5 py-1.5"
          >
            <option value="">All crops</option>
            <option value="olive">Olive</option>
            <option value="tomato">Tomato</option>
            <option value="potato">Potato</option>
            <option value="wheat">Wheat</option>
            <option value="citrus">Citrus</option>
            <option value="dates">Dates</option>
            <option value="pepper">Pepper</option>
          </select>

          <select
            value={directionFilter}
            onChange={(e) => setDirectionFilter(e.target.value)}
            className="rounded-lg border border-[var(--border)] bg-[var(--bg)] px-2.5 py-1.5"
          >
            <option value="">All directions</option>
            <option value="upward_price_pressure">Upward price pressure</option>
            <option value="downward_price_pressure">Downward price pressure</option>
            <option value="supply_shock">Supply shock</option>
            <option value="mixed">Mixed</option>
            <option value="uncertain">Uncertain</option>
          </select>

          <label className="inline-flex items-center gap-1.5 cursor-pointer ms-auto">
            <input
              type="checkbox"
              checked={onlyMyCrops}
              onChange={(e) => setOnlyMyCrops(e.target.checked)}
              className="accent-[var(--accent)]"
            />
            <span>My Crops alerts {myCrops.length > 0 ? `(${myCrops.join(", ")})` : ""}</span>
          </label>
        </div>

        {loading ? (
          <div className="text-sm text-[var(--text-muted)]">Loading market events...</div>
        ) : events.length === 0 ? (
          <div className="rounded-2xl border border-[var(--border)] bg-[var(--surface)] p-6 text-center text-sm text-[var(--text-muted)]">
            No market events recorded yet. Click &ldquo;Refresh Radar&rdquo; when SearXNG or a search provider is configured.
          </div>
        ) : (
          <div className="space-y-4">
            {events.map((ev) => (
              <article
                key={ev.id}
                className="rounded-2xl border border-[var(--border)] bg-[var(--surface)] p-4 space-y-3"
              >
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex items-center gap-2">
                    <span className="rounded-full bg-[var(--surface-2)] px-2.5 py-0.5 text-xs font-semibold uppercase">
                      {ev.crop}
                    </span>
                    <span className="rounded-full border border-[var(--border)] px-2 py-0.5 text-[11px]">
                      {ev.event_type}
                    </span>
                    <DirectionBadge direction={ev.direction} />
                  </div>
                  <span className="text-[11px] text-[var(--text-muted)]">
                    Confidence: <strong className="uppercase">{ev.confidence}</strong>
                  </span>
                </div>

                <div>
                  <h2 className="text-sm font-semibold">{ev.title}</h2>
                  {ev.summary && (
                    <p className="mt-1 text-xs text-[var(--text-muted)]">{ev.summary}</p>
                  )}
                </div>

                {ev.impact?.expected_pressure && (
                  <div className="rounded-xl border border-[var(--border)] bg-[var(--bg)] p-3 text-xs space-y-1.5">
                    <div className="font-semibold">
                      Structured Impact Estimate ({ev.impact.horizon} horizon)
                    </div>
                    <div>{ev.impact.expected_pressure}</div>
                    {ev.impact.assumptions?.length > 0 && (
                      <div className="text-[var(--text-muted)]">
                        <strong>Assumptions:</strong> {ev.impact.assumptions.join(" ")}
                      </div>
                    )}
                    {ev.impact.what_would_change_view && (
                      <div className="text-[var(--text-muted)]">
                        <strong>What would change view:</strong> {ev.impact.what_would_change_view}
                      </div>
                    )}
                    <div className="text-[11px] italic text-amber-700 dark:text-amber-400">
                      {ev.impact.disclaimer}
                    </div>
                  </div>
                )}

                <div className="flex flex-wrap items-center justify-between gap-2 text-[11px] text-[var(--text-muted)]">
                  <span>
                    Source: {ev.source_domain} • {ev.event_date || ev.fetched_at.slice(0, 10)}
                  </span>
                  <a
                    href={ev.source_url}
                    target="_blank"
                    rel="noopener noreferrer"
                    className="inline-flex items-center gap-1 text-[var(--accent)] hover:underline"
                  >
                    <span>View source</span>
                    <ExternalLink className="h-3 w-3" />
                  </a>
                </div>
              </article>
            ))}
          </div>
        )}
      </div>
    </div>
  );
}

function DirectionBadge({ direction }: { direction: string }) {
  if (direction === "upward_price_pressure") {
    return (
      <span className="inline-flex items-center gap-1 rounded-full bg-red-500/10 px-2 py-0.5 text-[11px] font-medium text-red-700 dark:text-red-300">
        <TrendingUp className="h-3 w-3" /> Upward price pressure
      </span>
    );
  }
  if (direction === "downward_price_pressure") {
    return (
      <span className="inline-flex items-center gap-1 rounded-full bg-green-500/10 px-2 py-0.5 text-[11px] font-medium text-green-700 dark:text-green-300">
        <TrendingDown className="h-3 w-3" /> Downward price pressure
      </span>
    );
  }
  return (
    <span className="inline-flex items-center gap-1 rounded-full bg-amber-500/10 px-2 py-0.5 text-[11px] font-medium text-amber-700 dark:text-amber-300">
      <AlertTriangle className="h-3 w-3" /> {direction.replaceAll("_", " ")}
    </span>
  );
}
