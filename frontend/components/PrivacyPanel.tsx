"use client";

import { AnimatePresence, motion } from "framer-motion";
import { Lock, ShieldCheck, X } from "lucide-react";

interface PrivacyPanelProps {
  open: boolean;
  onClose: () => void;
}

export function PrivacyPanel({ open, onClose }: PrivacyPanelProps) {
  return (
    <AnimatePresence>
      {open && (
        <motion.div
          initial={{ opacity: 0 }}
          animate={{ opacity: 1 }}
          exit={{ opacity: 0 }}
          className="fixed inset-0 z-50 flex items-center justify-center bg-black/75 p-4 backdrop-blur-sm"
          role="dialog"
          aria-modal="true"
          aria-labelledby="privacy-dialog-title"
        >
          <motion.div
            initial={{ opacity: 0, y: 12, scale: 0.98 }}
            animate={{ opacity: 1, y: 0, scale: 1 }}
            exit={{ opacity: 0, y: 8, scale: 0.98 }}
            transition={{ duration: 0.18 }}
            className="w-full max-w-lg rounded-2xl border border-slate-700 bg-slate-900 p-6 shadow-2xl"
          >
            <div className="flex items-start justify-between gap-4">
              <div className="flex items-center gap-2.5">
                <div className="rounded-lg border border-cyan-400/30 bg-cyan-500/10 p-2 text-cyan-300">
                  <ShieldCheck className="h-5 w-5" aria-hidden="true" />
                </div>
                <div>
                  <h2
                    id="privacy-dialog-title"
                    className="text-base font-semibold text-slate-50"
                  >
                    Privacy Behavior &amp; Prototype Boundaries
                  </h2>
                  <p className="text-xs text-slate-400">
                    Ephemeral handling by default
                  </p>
                </div>
              </div>
              <button
                type="button"
                onClick={onClose}
                aria-label="Close privacy details"
                className="rounded-lg p-1.5 text-slate-400 transition hover:bg-slate-800 hover:text-slate-100 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-cyan-400"
              >
                <X className="h-5 w-5" aria-hidden="true" />
              </button>
            </div>

            <div className="mt-4 space-y-3 text-sm text-slate-200 leading-relaxed">
              <div className="rounded-xl border border-slate-800 bg-slate-950/70 p-3.5">
                <div className="flex items-center gap-2 font-medium text-cyan-300">
                  <Lock className="h-4 w-4" aria-hidden="true" />
                  Uploads Are Not Saved by Default
                </div>
                <ul className="mt-2 list-disc space-y-1.5 pl-5 text-xs text-slate-300">
                  <li>
                    In this frontend prototype, all uploaded images remain
                    strictly in browser memory via temporary object URLs and an
                    in-memory canvas.
                  </li>
                  <li>
                    Nothing is persisted to <code>localStorage</code>,{" "}
                    <code>IndexedDB</code>, or external servers, and previews are
                    revoked automatically when you clear files or close the tab.
                  </li>
                  <li>
                    When connected to the planned FastAPI backend, uploads will
                    be processed ephemerally in memory with EXIF metadata
                    stripped and no persistent biometric storage.
                  </li>
                </ul>
              </div>

              <div className="rounded-xl border border-amber-400/30 bg-amber-500/10 p-3.5 text-xs text-amber-100">
                <p className="font-semibold text-amber-200">
                  Not Legal or Forensic Authentication
                </p>
                <p className="mt-1">
                  Handwriting analysis and signature screening produce
                  statistical estimates—not proof of identity, authorship, or
                  legal authenticity. Live API mode runs local PyTorch models;{" "}
                  <strong>MOCK / DEMO</strong> outputs appear only when Opt-In
                  Demo mode is explicitly selected.
                </p>
              </div>
            </div>

            <div className="mt-5 flex justify-end">
              <button
                type="button"
                onClick={onClose}
                className="rounded-lg bg-cyan-500 px-4 py-2 text-sm font-semibold text-slate-950 transition hover:bg-cyan-400 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-cyan-300"
              >
                Got it
              </button>
            </div>
          </motion.div>
        </motion.div>
      )}
    </AnimatePresence>
  );
}
