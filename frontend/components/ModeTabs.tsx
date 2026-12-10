"use client";

import { motion } from "framer-motion";
import { FileSignature, PenTool } from "lucide-react";
import type { DetectionMode } from "../lib/types";

interface ModeTabsProps {
  mode: DetectionMode;
  onChange: (mode: DetectionMode) => void;
}

const TABS: Array<{
  id: DetectionMode;
  label: string;
  description: string;
  icon: typeof PenTool;
}> = [
  {
    id: "handwriting",
    label: "Analyze Handwriting",
    description: "Human vs. synthetic/AI origin estimate",
    icon: PenTool,
  },
  {
    id: "signature",
    label: "Analyze Signature",
    description: "Single-image genuine-like vs. forgery-like screening",
    icon: FileSignature,
  },
];

export function ModeTabs({ mode, onChange }: ModeTabsProps) {
  return (
    <div
      role="tablist"
      aria-label="Detection mode"
      className="grid grid-cols-1 gap-2 rounded-2xl border border-slate-800 bg-slate-900/70 p-1.5 sm:grid-cols-2"
    >
      {TABS.map((tab) => {
        const Icon = tab.icon;
        const active = mode === tab.id;
        return (
          <button
            key={tab.id}
            type="button"
            role="tab"
            id={`tab-${tab.id}`}
            aria-selected={active}
            aria-controls={`panel-${tab.id}`}
            onClick={() => onChange(tab.id)}
            className={`relative flex items-center gap-3 rounded-xl px-4 py-3 text-left transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-cyan-400 ${
              active
                ? "text-slate-50"
                : "text-slate-400 hover:bg-slate-800/50 hover:text-slate-200"
            }`}
          >
            {active && (
              <motion.div
                layoutId="active-mode-pill"
                transition={{ type: "spring", stiffness: 380, damping: 32 }}
                className="absolute inset-0 rounded-xl border border-cyan-400/40 bg-slate-800/90 shadow-inner"
              />
            )}
            <span className="relative z-10 flex h-9 w-9 shrink-0 items-center justify-center rounded-lg border border-slate-700 bg-slate-950/70 text-cyan-300">
              <Icon className="h-4 w-4" aria-hidden="true" />
            </span>
            <span className="relative z-10 min-w-0">
              <span className="block text-sm font-semibold">{tab.label}</span>
              <span className="block truncate text-xs text-slate-400">
                {tab.description}
              </span>
            </span>
          </button>
        );
      })}
    </div>
  );
}
