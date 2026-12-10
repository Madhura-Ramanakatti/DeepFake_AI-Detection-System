"use client";

import { useCallback, useEffect, useState } from "react";
import Link from "next/link";
import { MotionConfig, motion } from "framer-motion";
import {
  Activity,
  ArrowRight,
  CheckCircle2,
  Cpu,
  FileSignature,
  History,
  Lock,
  PenTool,
  RefreshCw,
  Scale,
  ServerOff,
  SlidersHorizontal,
} from "lucide-react";
import { Header } from "../../components/Header";
import { PrivacyPanel } from "../../components/PrivacyPanel";
import { fetchBackendHealth } from "../../lib/apiClient";
import type { BackendHealthStatus, InferenceSourceMode } from "../../lib/types";

export default function DashboardPage() {
  const [inferenceMode, setInferenceMode] =
    useState<InferenceSourceMode>("live");
  const [privacyOpen, setPrivacyOpen] = useState(false);
  const [health, setHealth] = useState<BackendHealthStatus>({
    reachable: false,
    status: "offline",
    handwritingModelReady: false,
    signatureModelReady: false,
  });
  const [isRefreshing, setIsRefreshing] = useState(false);

  const refreshHealth = useCallback(async () => {
    setIsRefreshing(true);
    try {
      const h = await fetchBackendHealth();
      setHealth(h);
    } finally {
      setIsRefreshing(false);
    }
  }, []);

  useEffect(() => {
    void refreshHealth();
  }, [refreshHealth]);

  const statusTone =
    health.status === "ok"
      ? "border-emerald-400/40 bg-emerald-500/15 text-emerald-200"
      : health.status === "degraded"
        ? "border-amber-400/40 bg-amber-500/15 text-amber-200"
        : "border-rose-400/40 bg-rose-500/15 text-rose-200";

  return (
    <MotionConfig reducedMotion="user">
      <div className="forensic-grid min-h-screen flex flex-col">
        <Header
          inferenceMode={inferenceMode}
          onChangeInferenceMode={setInferenceMode}
          health={health}
          onRefreshHealth={() => void refreshHealth()}
          onOpenPrivacy={() => setPrivacyOpen(true)}
        />

        <main className="mx-auto w-full max-w-6xl flex-1 space-y-6 px-4 py-6 sm:px-6 lg:px-8">
          {/* Top Overview Bar */}
          <motion.section
            initial={{ opacity: 0, y: 10 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.25 }}
            className="flex flex-col justify-between gap-4 rounded-2xl border border-slate-800 bg-slate-900/80 p-6 sm:flex-row sm:items-center"
          >
            <div className="space-y-1">
              <h2 className="text-xl font-bold tracking-tight text-slate-50 sm:text-2xl">
                Analysis Dashboard
              </h2>
              <p className="text-sm text-slate-300">
                Choose a screening workflow below or verify local FastAPI model
                readiness before uploading an image.
              </p>
            </div>
            <div className="flex flex-wrap items-center gap-2.5">
              <Link
                href="/analyze"
                className="inline-flex items-center gap-2 rounded-xl border border-slate-700 bg-slate-950 px-3.5 py-2 text-xs font-semibold text-slate-200 transition hover:border-cyan-400/60 hover:text-cyan-200 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-cyan-400"
              >
                <SlidersHorizontal className="h-3.5 w-3.5 text-cyan-300" aria-hidden="true" />
                Open Tabbed Workspace
              </Link>
              <button
                type="button"
                onClick={() => void refreshHealth()}
                disabled={isRefreshing}
                className="inline-flex items-center gap-1.5 rounded-xl bg-cyan-500 px-3.5 py-2 text-xs font-semibold text-slate-950 transition hover:bg-cyan-400 disabled:opacity-60 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-cyan-300"
              >
                <RefreshCw
                  className={`h-3.5 w-3.5 ${isRefreshing ? "animate-spin" : ""}`}
                  aria-hidden="true"
                />
                Refresh API Health
              </button>
            </div>
          </motion.section>

          {/* Feature Launch Cards */}
          <section aria-labelledby="dashboard-workflows-heading" className="space-y-3">
            <h3
              id="dashboard-workflows-heading"
              className="text-sm font-semibold uppercase tracking-wider text-slate-400"
            >
              Screening Workflows
            </h3>

            <div className="grid grid-cols-1 gap-6 md:grid-cols-2">
              {/* Handwriting Workflow Card */}
              <div className="flex flex-col justify-between rounded-2xl border border-slate-800 bg-slate-900/75 p-6">
                <div className="space-y-3">
                  <div className="flex items-start justify-between gap-3">
                    <div className="flex items-center gap-3">
                      <span className="flex h-10 w-10 items-center justify-center rounded-xl border border-cyan-400/30 bg-cyan-500/10 text-cyan-300">
                        <PenTool className="h-5 w-5" aria-hidden="true" />
                      </span>
                      <div>
                        <h4 className="text-base font-semibold text-slate-50">
                          Handwriting Analysis
                        </h4>
                        <p className="font-mono text-[11px] text-slate-400">
                          POST /api/v1/analyze-handwriting
                        </p>
                      </div>
                    </div>

                    <span
                      className={`inline-flex items-center gap-1 rounded-full border px-2.5 py-0.5 text-[11px] font-medium ${
                        !health.reachable
                          ? "border-slate-700 bg-slate-950 text-slate-400"
                          : health.handwritingModelReady
                            ? "border-emerald-400/40 bg-emerald-500/10 text-emerald-200"
                            : "border-amber-400/40 bg-amber-500/10 text-amber-200"
                      }`}
                    >
                      {!health.reachable
                        ? "API Offline"
                        : health.handwritingModelReady
                          ? "Model Ready"
                          : "Not Loaded"}
                    </span>
                  </div>

                  <p className="text-sm leading-relaxed text-slate-300">
                    Estimates whether uploaded handwriting appears{" "}
                    <em>Human-written</em> or <em>Synthetic / AI-generated</em>{" "}
                    (or flags <em>Uncertain</em> when cues conflict or quality is
                    low).
                  </p>

                  <div className="rounded-xl border border-slate-800 bg-slate-950/75 p-3 text-xs text-slate-300">
                    <p className="font-semibold text-slate-200">
                      Intended Input
                    </p>
                    <p className="mt-1 text-slate-400">
                      1 image (PNG, JPG/JPEG, or WebP, max 10 MB) cropped tightly
                      around a horizontal handwritten line or short text block
                      (160×64 px+ recommended).
                    </p>
                  </div>
                </div>

                <div className="mt-5 flex flex-wrap items-center gap-3">
                  <Link
                    href="/handwriting"
                    className="inline-flex items-center gap-2 rounded-xl bg-cyan-500 px-4 py-2.5 text-sm font-semibold text-slate-950 transition hover:bg-cyan-400 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-cyan-300"
                  >
                    Start Handwriting Analysis
                    <ArrowRight className="h-4 w-4" aria-hidden="true" />
                  </Link>
                </div>
              </div>

              {/* Signature Workflow Card */}
              <div className="flex flex-col justify-between rounded-2xl border border-slate-800 bg-slate-900/75 p-6">
                <div className="space-y-3">
                  <div className="flex items-start justify-between gap-3">
                    <div className="flex items-center gap-3">
                      <span className="flex h-10 w-10 items-center justify-center rounded-xl border border-cyan-400/30 bg-cyan-500/10 text-cyan-300">
                        <FileSignature className="h-5 w-5" aria-hidden="true" />
                      </span>
                      <div>
                        <h4 className="text-base font-semibold text-slate-50">
                          Signature Analysis
                        </h4>
                        <p className="font-mono text-[11px] text-slate-400">
                          POST /api/v1/analyze-signature
                        </p>
                      </div>
                    </div>

                    <span
                      className={`inline-flex items-center gap-1 rounded-full border px-2.5 py-0.5 text-[11px] font-medium ${
                        !health.reachable
                          ? "border-slate-700 bg-slate-950 text-slate-400"
                          : health.signatureModelReady
                            ? "border-emerald-400/40 bg-emerald-500/10 text-emerald-200"
                            : "border-amber-400/40 bg-amber-500/10 text-amber-200"
                      }`}
                    >
                      {!health.reachable
                        ? "API Offline"
                        : health.signatureModelReady
                          ? "Model Ready"
                          : "Not Loaded"}
                    </span>
                  </div>

                  <p className="text-sm leading-relaxed text-slate-300">
                    Screens a single signature image into <em>Genuine-like</em>,{" "}
                    <em>Forgery-like</em> (human skilled forgery patterns only), or{" "}
                    <em>Inconclusive</em>. Does not check AI-generated signatures or
                    verify signer identity against a reference.
                  </p>

                  <div className="rounded-xl border border-slate-800 bg-slate-950/75 p-3 text-xs text-slate-300">
                    <p className="font-semibold text-slate-200">
                      Intended Input
                    </p>
                    <p className="mt-1 text-slate-400">
                      1 image (PNG, JPG/JPEG, or WebP, max 10 MB) cleanly cropped
                      around an isolated signature on a light, evenly lit
                      background (160×64 px+ recommended).
                    </p>
                  </div>
                </div>

                <div className="mt-5 flex flex-wrap items-center gap-3">
                  <Link
                    href="/signature"
                    className="inline-flex items-center gap-2 rounded-xl bg-cyan-500 px-4 py-2.5 text-sm font-semibold text-slate-950 transition hover:bg-cyan-400 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-cyan-300"
                  >
                    Start Signature Analysis
                    <ArrowRight className="h-4 w-4" aria-hidden="true" />
                  </Link>
                </div>
              </div>
            </div>
          </section>

          {/* Real API/Model Readiness + Honest Recent Activity Notice */}
          <section className="grid grid-cols-1 gap-6 lg:grid-cols-12">
            {/* Live Health Status Card (real GET /api/v1/health fields only) */}
            <div className="rounded-2xl border border-slate-800 bg-slate-900/75 p-6 lg:col-span-7">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex items-center gap-2">
                  <Activity className="h-4 w-4 text-cyan-300" aria-hidden="true" />
                  <h3 className="text-base font-semibold text-slate-50">
                    Backend API &amp; Model Readiness
                  </h3>
                </div>
                <span
                  className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-xs font-medium ${statusTone}`}
                >
                  {health.status === "ok" ? (
                    <CheckCircle2 className="h-3.5 w-3.5" aria-hidden="true" />
                  ) : (
                    <ServerOff className="h-3.5 w-3.5" aria-hidden="true" />
                  )}
                  {health.status === "ok"
                    ? "API: Models Ready"
                    : health.status === "degraded"
                      ? "API: Degraded"
                      : "API: Offline"}
                </span>
              </div>

              <dl className="mt-4 grid grid-cols-1 gap-3 sm:grid-cols-3">
                <div className="rounded-xl border border-slate-800 bg-slate-950/75 p-3">
                  <dt className="flex items-center gap-1.5 text-[11px] text-slate-400">
                    <Cpu className="h-3.5 w-3.5 text-cyan-300" aria-hidden="true" />
                    Inference Device
                  </dt>
                  <dd className="mt-1 font-mono text-sm font-semibold text-slate-100">
                    {health.reachable && health.device ? health.device : "Offline"}
                  </dd>
                </div>

                <div className="rounded-xl border border-slate-800 bg-slate-950/75 p-3">
                  <dt className="text-[11px] text-slate-400">
                    Handwriting Checkpoint
                  </dt>
                  <dd className="mt-1 font-mono text-sm font-semibold text-slate-100">
                    {health.reachable
                      ? health.handwritingModelReady
                        ? health.handwritingModelVersion ?? "ready"
                        : "not ready"
                      : "unavailable"}
                  </dd>
                </div>

                <div className="rounded-xl border border-slate-800 bg-slate-950/75 p-3">
                  <dt className="text-[11px] text-slate-400">
                    Signature Checkpoint
                  </dt>
                  <dd className="mt-1 font-mono text-sm font-semibold text-slate-100">
                    {health.reachable
                      ? health.signatureModelReady
                        ? health.signatureModelVersion ?? "ready"
                        : "not ready"
                      : "unavailable"}
                  </dd>
                </div>
              </dl>

              {!health.reachable && health.error && (
                <p className="mt-3 rounded-xl border border-rose-500/30 bg-rose-500/10 px-3 py-2 text-xs text-rose-200">
                  Backend unreachable ({health.error}). Live API mode will report
                  an explicit error rather than substituting mock results; Opt-In Demo
                  remains available in the analysis header.
                </p>
              )}
            </div>

            {/* Honest Ephemeral Privacy / No Recent Activity Card */}
            <div className="flex flex-col justify-between rounded-2xl border border-slate-800 bg-slate-900/75 p-6 lg:col-span-5">
              <div className="space-y-2.5">
                <div className="flex items-center gap-2">
                  <History className="h-4 w-4 text-cyan-300" aria-hidden="true" />
                  <h3 className="text-base font-semibold text-slate-50">
                    Recent Activity (Not Stored)
                  </h3>
                </div>
                <div className="rounded-xl border border-slate-800 bg-slate-950/75 p-3.5 text-xs leading-relaxed text-slate-300">
                  <p className="flex items-center gap-1.5 font-semibold text-cyan-200">
                    <Lock className="h-3.5 w-3.5" aria-hidden="true" />
                    Ephemeral Processing Policy
                  </p>
                  <p className="mt-1.5 text-slate-400">
                    No upload history or activity log is recorded. Images remain in
                    transient memory during screening, EXIF metadata is stripped, and
                    no files or results are written to disk or browser storage.
                  </p>
                </div>
              </div>

              <div className="mt-4 flex items-start gap-2 rounded-xl border border-amber-400/30 bg-amber-500/10 p-3 text-[11px] leading-relaxed text-amber-100">
                <Scale
                  className="mt-0.5 h-3.5 w-3.5 shrink-0 text-amber-300"
                  aria-hidden="true"
                />
                <span>
                  Prototype estimates are not proof of authorship, identity, or
                  legal authenticity.
                </span>
              </div>
            </div>
          </section>
        </main>

        <footer className="border-t border-slate-800/80 bg-slate-950/70 px-4 py-4 text-center text-xs text-slate-400">
          DeepFake AI Detection System · Handwriting Analysis and Signature
          Comparison · Research Prototype (Ephemeral Processing — Uploads Not
          Saved by Default)
        </footer>

        <PrivacyPanel
          open={privacyOpen}
          onClose={() => setPrivacyOpen(false)}
        />
      </div>
    </MotionConfig>
  );
}
