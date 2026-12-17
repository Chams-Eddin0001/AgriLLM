"use client";

import React, { useState } from "react";
import { AlertTriangle, CheckCircle2, HelpCircle, ShieldAlert } from "lucide-react";
import { apiFetch } from "@/lib/api";
import type { DiagnosisResult } from "@/lib/types";

export function DiagnosisCard({
  diagnosis,
  attachmentId,
}: {
  diagnosis: DiagnosisResult;
  attachmentId?: string;
}) {
  const [feedbackSent, setFeedbackSent] = useState(false);
  const [showCorrection, setShowCorrection] = useState(false);
  const [userLabel, setUserLabel] = useState("");
  const [consentToTrain, setConsentToTrain] = useState(false);

  const isUncertain = diagnosis.diagnosis_status === "uncertain" || diagnosis.needs_better_photo;
  const isHealthy = diagnosis.diagnosis_status === "healthy";
  const notPlant = !diagnosis.is_plant || diagnosis.diagnosis_status === "not_plant";

  const submitVisionFeedback = async (isCorrect: boolean) => {
    if (!attachmentId) return;
    const res = await apiFetch("/api/vision/feedback", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        attachment_id: attachmentId,
        is_correct: isCorrect,
        predicted_label: diagnosis.likely_disease || diagnosis.candidates?.[0]?.disease_id || null,
        user_label: isCorrect ? null : userLabel.trim() || null,
        confidence: diagnosis.confidence || 0,
        consent_to_train: consentToTrain,
      }),
    });
    if (res.ok) {
      setFeedbackSent(true);
      setShowCorrection(false);
    }
  };

  return (
    <div
      className="mt-2 rounded-xl border border-[var(--border)] bg-[var(--bg)] p-3.5 text-xs space-y-2.5"
      dir="auto"
    >
      <div className="flex items-center justify-between gap-2">
        <div className="flex items-center gap-1.5 font-semibold text-sm">
          {notPlant ? (
            <ShieldAlert className="h-4 w-4 text-red-500" />
          ) : isUncertain ? (
            <HelpCircle className="h-4 w-4 text-amber-500" />
          ) : isHealthy ? (
            <CheckCircle2 className="h-4 w-4 text-green-600" />
          ) : (
            <AlertTriangle className="h-4 w-4 text-amber-600" />
          )}
          <span>
            {notPlant
              ? "Not a plant photo"
              : isUncertain
              ? "Uncertain — needs clearer photo or expert review"
              : isHealthy
              ? "Healthy plant"
              : diagnosis.likely_disease || "Preliminary match"}
          </span>
        </div>
        <span className="rounded-full bg-[var(--surface-2)] px-2 py-0.5 font-mono text-[11px]">
          {Math.round((diagnosis.confidence || 0) * 100)}%
        </span>
      </div>

      {diagnosis.crop && (
        <div className="text-[var(--text-muted)]">
          Crop: <span className="font-medium text-[var(--text)]">{diagnosis.crop}</span>
        </div>
      )}

      {diagnosis.candidates && diagnosis.candidates.length > 0 && (
        <div className="space-y-1">
          <div className="font-medium text-[var(--text-muted)]">Candidate problems:</div>
          <div className="space-y-1">
            {diagnosis.candidates.map((c, idx) => (
              <div
                key={idx}
                className="flex items-center justify-between rounded-lg border border-[var(--border)] bg-[var(--surface)] px-2.5 py-1.5"
              >
                <span className="font-medium">{c.display_name}</span>
                <span className="rounded bg-[var(--surface-2)] px-1.5 py-0.5 text-[10px] uppercase">
                  {c.likelihood}
                </span>
              </div>
            ))}
          </div>
        </div>
      )}

      {diagnosis.cure &&
        (diagnosis.cure.organic?.length > 0 ||
          diagnosis.cure.chemical?.length > 0 ||
          diagnosis.cure.prevention?.length > 0) && (
          <div className="grid gap-2 sm:grid-cols-3 pt-1">
            {diagnosis.cure.organic?.length > 0 && (
              <div className="rounded-lg bg-[var(--surface)] p-2 border border-[var(--border)]">
                <div className="font-semibold text-green-700 dark:text-green-400 mb-1">Organic</div>
                <ul className="list-disc ps-4 space-y-0.5">
                  {diagnosis.cure.organic.map((item, i) => (
                    <li key={i}>{item}</li>
                  ))}
                </ul>
              </div>
            )}
            {diagnosis.cure.chemical?.length > 0 && (
              <div className="rounded-lg bg-[var(--surface)] p-2 border border-[var(--border)]">
                <div className="font-semibold text-amber-700 dark:text-amber-400 mb-1">
                  Chemical (confirm dose)
                </div>
                <ul className="list-disc ps-4 space-y-0.5">
                  {diagnosis.cure.chemical.map((item, i) => (
                    <li key={i}>{item}</li>
                  ))}
                </ul>
              </div>
            )}
            {diagnosis.cure.prevention?.length > 0 && (
              <div className="rounded-lg bg-[var(--surface)] p-2 border border-[var(--border)]">
                <div className="font-semibold text-blue-700 dark:text-blue-400 mb-1">Prevention</div>
                <ul className="list-disc ps-4 space-y-0.5">
                  {diagnosis.cure.prevention.map((item, i) => (
                    <li key={i}>{item}</li>
                  ))}
                </ul>
              </div>
            )}
          </div>
        )}

      {attachmentId && !feedbackSent && (
        <div className="border-t border-[var(--border)] pt-2 space-y-2">
          <label className="flex items-center gap-1.5 text-[11px] text-[var(--text-muted)] cursor-pointer">
            <input
              type="checkbox"
              checked={consentToTrain}
              onChange={(e) => setConsentToTrain(e.target.checked)}
              className="accent-[var(--accent)]"
            />
            <span>Allow this EXIF-stripped photo to improve AgriLLM plant vision (opt-in)</span>
          </label>
          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              onClick={() => submitVisionFeedback(true)}
              className="rounded-md border border-[var(--border)] bg-[var(--surface)] px-2.5 py-1 text-[11px] hover:border-[var(--accent)]"
            >
              Correct
            </button>
            <button
              type="button"
              onClick={() => setShowCorrection((s) => !s)}
              className="rounded-md border border-[var(--border)] bg-[var(--surface)] px-2.5 py-1 text-[11px] hover:border-red-500"
            >
              Wrong
            </button>
          </div>
          {showCorrection && (
            <div className="flex gap-1.5">
              <input
                type="text"
                value={userLabel}
                onChange={(e) => setUserLabel(e.target.value)}
                placeholder="Correct disease or crop label..."
                className="flex-1 rounded-md border border-[var(--border)] bg-[var(--surface)] px-2 py-1 text-[11px]"
              />
              <button
                type="button"
                onClick={() => submitVisionFeedback(false)}
                className="rounded-md bg-[var(--accent)] px-2.5 py-1 text-[11px] text-white"
              >
                Submit
              </button>
            </div>
          )}
        </div>
      )}

      {feedbackSent && (
        <div className="border-t border-[var(--border)] pt-1.5 text-[11px] text-green-700 dark:text-green-400">
          Thank you — vision feedback recorded.
        </div>
      )}

      {diagnosis.disclaimer && (
        <div className="border-t border-[var(--border)] pt-1.5 text-[11px] text-[var(--text-muted)]">
          {diagnosis.disclaimer}
        </div>
      )}
    </div>
  );
}
