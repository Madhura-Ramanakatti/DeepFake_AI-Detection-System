"use client";

import { AlertTriangle, Cpu } from "lucide-react";

interface MockBadgeProps {
  compact?: boolean;
  isMock?: boolean;
  label?: string;
}

export function MockBadge({
  compact = false,
  isMock = true,
  label,
}: MockBadgeProps) {
  if (!isMock) {
    if (compact) {
      return (
        <span
          className="inline-flex items-center gap-1.5 rounded-full border border-emerald-400/50 bg-emerald-500/15 px-2.5 py-0.5 font-mono text-[11px] font-semibold uppercase tracking-wider text-emerald-200"
          title="Connected to live FastAPI PyTorch inference"
        >
          <Cpu className="h-3.5 w-3.5 text-emerald-300" aria-hidden="true" />
          LIVE MODEL
        </span>
      );
    }

    return (
      <div
        role="status"
        className="flex items-start gap-2.5 rounded-xl border border-emerald-400/35 bg-emerald-500/10 px-3.5 py-2.5 text-xs text-emerald-100"
      >
        <Cpu
          className="mt-0.5 h-4 w-4 shrink-0 text-emerald-300"
          aria-hidden="true"
        />
        <div>
          <span className="font-mono font-semibold uppercase tracking-wider text-emerald-200">
            {label ?? "LIVE FASTAPI INFERENCE — Research Prototype Estimate"}
          </span>
          <p className="mt-0.5 text-emerald-100/90 leading-relaxed">
            Requests go directly to the FastAPI backend. If real inference
            fails, an explicit error is shown—mock results are never silently
            substituted.
          </p>
        </div>
      </div>
    );
  }

  if (compact) {
    return (
      <span
        className="inline-flex items-center gap-1.5 rounded-full border border-amber-400/50 bg-amber-500/15 px-2.5 py-0.5 font-mono text-[11px] font-semibold uppercase tracking-wider text-amber-200"
        title="Mock demonstration mode only"
      >
        <AlertTriangle className="h-3.5 w-3.5 text-amber-300" aria-hidden="true" />
        MOCK / DEMO
      </span>
    );
  }

  return (
    <div
      role="status"
      className="flex items-start gap-2.5 rounded-xl border border-amber-400/40 bg-amber-500/10 px-3.5 py-2.5 text-xs text-amber-100"
    >
      <AlertTriangle
        className="mt-0.5 h-4 w-4 shrink-0 text-amber-300"
        aria-hidden="true"
      />
      <div>
        <span className="font-mono font-semibold uppercase tracking-wider text-amber-200">
          {label ?? "MOCK / DEMO MODE — Simulated Output (Opt-In)"}
        </span>
        <p className="mt-0.5 text-amber-100/90 leading-relaxed">
          All classification labels, probabilities, and similarity scores shown in
          MOCK/DEMO mode are simulated placeholders—never treat them as real
          predictions.
        </p>
      </div>
    </div>
  );
}
