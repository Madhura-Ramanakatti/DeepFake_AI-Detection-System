"use client";

import { useCallback, useEffect, useState } from "react";
import Link from "next/link";
import { MotionConfig, motion } from "framer-motion";
import {
  ArrowRight,
  Compass,
  FileSignature,
  LayoutDashboard,
  Lock,
  PenTool,
  Scale,
  ScanSearch,
  Sparkles,
} from "lucide-react";
import { Header } from "../components/Header";
import { PrivacyPanel } from "../components/PrivacyPanel";
import { fetchBackendHealth } from "../lib/apiClient";
import type { BackendHealthStatus, InferenceSourceMode } from "../lib/types";

export default function LandingPage() {
  const [inferenceMode, setInferenceMode] =
    useState<InferenceSourceMode>("live");
  const [privacyOpen, setPrivacyOpen] = useState(false);
  const [health, setHealth] = useState<BackendHealthStatus>({
    reachable: false,
    status: "offline",
    handwritingModelReady: false,
    signatureModelReady: false,
  });

  const refreshHealth = useCallback(async () => {
    const h = await fetchBackendHealth();
    setHealth(h);
  }, []);

  useEffect(() => {
    void refreshHealth();
  }, [refreshHealth]);

  return (
    <MotionConfig reducedMotion="user">
      <div className="forensic-grid relative min-h-screen flex flex-col overflow-x-hidden">
        {/* Subtle atmospheric lighting backdrop matching dark cyan forensic palette */}
        <div
          aria-hidden="true"
          className="pointer-events-none absolute inset-x-0 top-0 -z-10 h-[520px] bg-[radial-gradient(ellipse_75%_55%_at_50%_0%,rgba(34,211,238,0.14),rgba(13,19,31,0.4)_55%,transparent_100%)]"
        />

        <Header
          inferenceMode={inferenceMode}
          onChangeInferenceMode={setInferenceMode}
          health={health}
          onRefreshHealth={() => void refreshHealth()}
          onOpenPrivacy={() => setPrivacyOpen(true)}
        />

        <main className="mx-auto w-full max-w-6xl flex-1 px-4 py-10 sm:px-6 sm:py-14 lg:px-8">
          {/* Hero Section */}
          <motion.section
            initial={{ opacity: 0, y: 14 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.35 }}
            className="relative overflow-hidden rounded-3xl border border-slate-800/90 bg-slate-950/85 p-7 shadow-2xl shadow-cyan-950/20 backdrop-blur sm:p-11 lg:p-14"
          >
            <div
              aria-hidden="true"
              className="pointer-events-none absolute -right-24 -top-24 h-72 w-72 rounded-full bg-cyan-500/10 blur-3xl"
            />
            <div
              aria-hidden="true"
              className="pointer-events-none absolute -bottom-24 left-12 h-64 w-64 rounded-full bg-emerald-500/10 blur-3xl"
            />

            <div className="relative z-10 max-w-3xl space-y-6">
              <div className="inline-flex items-center gap-2 rounded-full border border-cyan-400/35 bg-cyan-500/10 px-3.5 py-1 text-xs font-medium text-cyan-200">
                <Sparkles className="h-3.5 w-3.5 text-cyan-300" aria-hidden="true" />
                Research Prototype · Ephemeral In-Memory Document Screening
              </div>

              <div className="space-y-2.5">
                <h2 className="text-3xl font-bold tracking-tight text-slate-50 sm:text-5xl sm:leading-[1.1]">
                  DeepFake AI Detection System
                </h2>
                <p className="text-base font-medium text-cyan-300 sm:text-xl">
                  Handwriting Analysis and Signature Comparison
                </p>
              </div>

              <p className="text-sm leading-relaxed text-slate-300 sm:text-base">
                An experimental computer-vision research prototype built to estimate{" "}
                <strong className="font-semibold text-slate-100">
                  handwriting origin
                </strong>{" "}
                (human-written vs. synthetic/AI-generated strokes) and screen{" "}
                <strong className="font-semibold text-slate-100">
                  individual signature images
                </strong>{" "}
                (genuine-like vs. human forgery-like patterns) using separate,
                task-dedicated models and local image-quality checks.
              </p>

              <div className="flex flex-wrap items-center gap-3 pt-1">
                <Link
                  href="/dashboard"
                  className="inline-flex items-center gap-2 rounded-xl bg-cyan-500 px-5 py-3 text-sm font-semibold text-slate-950 shadow-lg shadow-cyan-500/20 transition hover:bg-cyan-400 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-cyan-300"
                >
                  <LayoutDashboard className="h-4 w-4" aria-hidden="true" />
                  Open Dashboard
                  <ArrowRight className="h-4 w-4" aria-hidden="true" />
                </Link>

                <a
                  href="#features"
                  className="inline-flex items-center gap-2 rounded-xl border border-slate-700 bg-slate-900/90 px-5 py-3 text-sm font-semibold text-slate-100 transition hover:border-cyan-400/60 hover:bg-slate-800 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-cyan-400"
                >
                  <Compass className="h-4 w-4 text-cyan-300" aria-hidden="true" />
                  Explore Features
                </a>

                <Link
                  href="/analyze"
                  className="inline-flex items-center gap-1.5 rounded-xl border border-slate-800 bg-slate-950/80 px-4 py-3 text-sm font-medium text-slate-300 transition hover:border-slate-600 hover:text-slate-100 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-cyan-400"
                >
                  <ScanSearch className="h-4 w-4 text-slate-400" aria-hidden="true" />
                  Tabbed Workspace
                </Link>
              </div>
            </div>
          </motion.section>

          {/* Concise Legal / Epistemic Notice */}
          <section
            aria-label="Research prototype and non-proof notice"
            className="mt-6 grid grid-cols-1 gap-4 md:grid-cols-2"
          >
            <div className="flex items-start gap-3 rounded-2xl border border-amber-400/30 bg-amber-500/10 p-4 text-xs text-amber-100">
              <Scale
                className="mt-0.5 h-4 w-4 shrink-0 text-amber-300"
                aria-hidden="true"
              />
              <p className="leading-relaxed">
                <strong className="text-amber-200">
                  Estimates Only — Not Forensic Proof:
                </strong>{" "}
                Outputs are statistical research estimates, never proof of human
                or AI authorship, signer identity, or legal signature authenticity.
              </p>
            </div>

            <div className="flex items-start gap-3 rounded-2xl border border-slate-800 bg-slate-900/80 p-4 text-xs text-slate-200">
              <Lock
                className="mt-0.5 h-4 w-4 shrink-0 text-cyan-300"
                aria-hidden="true"
              />
              <p className="leading-relaxed">
                <strong className="text-slate-100">
                  Ephemeral Privacy by Default:
                </strong>{" "}
                Images remain in transient memory with EXIF metadata stripped—never
                saved to disk or browser storage unless explicitly changed.
              </p>
            </div>
          </section>

          {/* Feature Cards Section */}
          <section id="features" aria-labelledby="features-heading" className="mt-12 space-y-5">
            <div className="flex flex-col gap-1 sm:flex-row sm:items-end sm:justify-between">
              <div>
                <h3
                  id="features-heading"
                  className="text-xl font-bold tracking-tight text-slate-50 sm:text-2xl"
                >
                  Two Independent Analysis Workflows
                </h3>
                <p className="text-sm text-slate-400">
                  Handwriting origin estimation and single-image signature screening
                  use separate models and dedicated evaluation rules.
                </p>
              </div>
              <Link
                href="/dashboard"
                className="inline-flex items-center gap-1 text-xs font-semibold text-cyan-300 transition hover:text-cyan-200 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-cyan-400"
              >
                View readiness &amp; inputs on Dashboard
                <ArrowRight className="h-3.5 w-3.5" aria-hidden="true" />
              </Link>
            </div>

            <div className="grid grid-cols-1 gap-6 md:grid-cols-2">
              {/* Feature 1: Handwriting Analysis */}
              <div className="group flex flex-col justify-between rounded-2xl border border-slate-800 bg-slate-900/75 p-6 transition hover:border-cyan-400/50">
                <div className="space-y-3">
                  <div className="flex items-center justify-between gap-3">
                    <span className="flex h-11 w-11 items-center justify-center rounded-xl border border-cyan-400/30 bg-cyan-500/10 text-cyan-300">
                      <PenTool className="h-5 w-5" aria-hidden="true" />
                    </span>
                    <span className="rounded-full border border-slate-700 bg-slate-950 px-2.5 py-0.5 font-mono text-[11px] text-slate-300">
                      /handwriting
                    </span>
                  </div>

                  <h4 className="text-lg font-semibold text-slate-50">
                    Handwriting Analysis
                  </h4>

                  <p className="text-sm leading-relaxed text-slate-300">
                    Screens a cropped handwriting sample for stroke-texture cues to
                    estimate whether it is <em>Human-written</em>,{" "}
                    <em>Synthetic / AI-generated</em>, or <em>Uncertain</em>, paired
                    with rotation, resolution, blur, glare, and crop checks.
                  </p>

                  <p className="rounded-xl border border-slate-800 bg-slate-950/70 px-3 py-2 text-xs text-slate-400">
                    <strong className="text-slate-200">Intended input:</strong> One
                    PNG, JPG/JPEG, or WebP crop of a horizontal handwritten line or
                    short text block.
                  </p>
                </div>

                <div className="mt-6 flex flex-wrap items-center gap-3">
                  <Link
                    href="/handwriting"
                    className="inline-flex items-center gap-2 rounded-xl bg-cyan-500 px-4 py-2.5 text-sm font-semibold text-slate-950 transition hover:bg-cyan-400 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-cyan-300"
                  >
                    Open Handwriting Analysis
                    <ArrowRight className="h-4 w-4" aria-hidden="true" />
                  </Link>
                </div>
              </div>

              {/* Feature 2: Signature Analysis */}
              <div className="group flex flex-col justify-between rounded-2xl border border-slate-800 bg-slate-900/75 p-6 transition hover:border-cyan-400/50">
                <div className="space-y-3">
                  <div className="flex items-center justify-between gap-3">
                    <span className="flex h-11 w-11 items-center justify-center rounded-xl border border-cyan-400/30 bg-cyan-500/10 text-cyan-300">
                      <FileSignature className="h-5 w-5" aria-hidden="true" />
                    </span>
                    <span className="rounded-full border border-slate-700 bg-slate-950 px-2.5 py-0.5 font-mono text-[11px] text-slate-300">
                      /signature
                    </span>
                  </div>

                  <h4 className="text-lg font-semibold text-slate-50">
                    Signature Analysis
                  </h4>

                  <p className="text-sm leading-relaxed text-slate-300">
                    Screens one isolated signature image into <em>Genuine-like</em>,{" "}
                    <em>Forgery-like</em> (human skilled forgery patterns only), or{" "}
                    <em>Inconclusive</em> when confidence or crop quality is
                    inadequate. Does not match against a reference or detect AI
                    forgeries.
                  </p>

                  <p className="rounded-xl border border-slate-800 bg-slate-950/70 px-3 py-2 text-xs text-slate-400">
                    <strong className="text-slate-200">Intended input:</strong> One
                    cleanly cropped PNG, JPG/JPEG, or WebP signature image on a light
                    background.
                  </p>
                </div>

                <div className="mt-6 flex flex-wrap items-center gap-3">
                  <Link
                    href="/signature"
                    className="inline-flex items-center gap-2 rounded-xl bg-cyan-500 px-4 py-2.5 text-sm font-semibold text-slate-950 transition hover:bg-cyan-400 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-cyan-300"
                  >
                    Open Signature Analysis
                    <ArrowRight className="h-4 w-4" aria-hidden="true" />
                  </Link>
                </div>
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
