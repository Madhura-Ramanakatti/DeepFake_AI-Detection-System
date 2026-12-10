"use client";

import { useEffect, useRef, useState } from "react";
import { motion } from "framer-motion";
import {
  AlertCircle,
  AlertTriangle,
  CheckCircle2,
  FileSignature,
  HelpCircle,
  Loader2,
  RotateCcw,
  RotateCw,
  Scale,
  Trash2,
} from "lucide-react";
import { callLiveSingleSignatureAnalysis } from "../lib/apiClient";
import { createDemoImageFile } from "../lib/demoAssets";
import {
  analyzeSignatureImageQuality,
  fileToUploadedImageItem,
  formatBytes,
  rotateUploadedImage,
} from "../lib/imageQuality";
import { runMockSingleSignatureAnalysis } from "../lib/mockInference";
import type {
  ImageQualityReport,
  InferenceSourceMode,
  SingleSignatureAnalysisResult,
  SingleSignatureOutcome,
  SingleSignatureScenario,
  UploadedImageItem,
} from "../lib/types";
import { Dropzone } from "./Dropzone";
import { MockBadge } from "./MockBadge";

const OUTCOME_STYLE: Record<
  SingleSignatureOutcome,
  { border: string; badge: string; icon: typeof CheckCircle2; text: string }
> = {
  genuine_like: {
    border: "border-emerald-400/40",
    badge: "bg-emerald-500/15 text-emerald-200 border-emerald-400/40",
    icon: CheckCircle2,
    text: "Genuine-like",
  },
  forgery_like: {
    border: "border-rose-400/40",
    badge: "bg-rose-500/15 text-rose-200 border-rose-400/40",
    icon: AlertCircle,
    text: "Forgery-like",
  },
  inconclusive: {
    border: "border-amber-400/40",
    badge: "bg-amber-500/15 text-amber-200 border-amber-400/40",
    icon: HelpCircle,
    text: "Inconclusive",
  },
};

interface SignatureWorkspaceProps {
  inferenceMode: InferenceSourceMode;
  onSwitchToMock: () => void;
}

export function SignatureWorkspace({
  inferenceMode,
  onSwitchToMock,
}: SignatureWorkspaceProps) {
  const [item, setItem] = useState<UploadedImageItem | null>(null);
  const [quality, setQuality] = useState<ImageQualityReport | null>(null);
  const [scenario, setScenario] =
    useState<SingleSignatureScenario>("inconclusive");
  const [status, setStatus] = useState<
    "idle" | "analyzing" | "error" | "done"
  >("idle");
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [result, setResult] = useState<SingleSignatureAnalysisResult | null>(
    null
  );
  const [isRotating, setIsRotating] = useState(false);

  const isMockMode = inferenceMode === "mock";

  const itemTrack = useRef<UploadedImageItem | null>(null);
  itemTrack.current = item;

  useEffect(() => {
    return () => {
      if (itemTrack.current) {
        URL.revokeObjectURL(itemTrack.current.previewUrl);
      }
    };
  }, []);

  const clearUpload = () => {
    if (item) {
      URL.revokeObjectURL(item.previewUrl);
    }
    setItem(null);
    setQuality(null);
    setResult(null);
    setErrorMessage(null);
    setStatus("idle");
  };

  const ingestFile = async (
    file: File,
    options?: { isDemoSyntheticAsset?: boolean }
  ) => {
    setErrorMessage(null);
    setResult(null);
    setStatus("idle");

    try {
      const uploaded = await fileToUploadedImageItem(file, options);
      const qReport = await analyzeSignatureImageQuality(
        uploaded.previewUrl,
        uploaded.width,
        uploaded.height
      );
      if (item) {
        URL.revokeObjectURL(item.previewUrl);
      }
      setItem(uploaded);
      setQuality(qReport);
    } catch (err) {
      setErrorMessage(
        err instanceof Error ? err.message : "Failed to load signature image."
      );
      setStatus("error");
    }
  };

  const handleLoadDemo = async (
    kind: "signature_query" | "signature_degraded"
  ) => {
    try {
      const demoFile = await createDemoImageFile(kind);
      await ingestFile(demoFile, { isDemoSyntheticAsset: true });
    } catch (err) {
      setErrorMessage(
        err instanceof Error ? err.message : "Failed to generate demo signature."
      );
      setStatus("error");
    }
  };

  const handleRotate = async (direction: "ccw" | "cw") => {
    if (!item || isRotating || status === "analyzing") return;
    setIsRotating(true);
    setErrorMessage(null);
    setResult(null);
    setStatus("idle");

    try {
      const rotated = await rotateUploadedImage(item, direction);
      const qReport = await analyzeSignatureImageQuality(
        rotated.previewUrl,
        rotated.width,
        rotated.height
      );
      URL.revokeObjectURL(item.previewUrl);
      setItem(rotated);
      setQuality(qReport);
    } catch (err) {
      setErrorMessage(
        err instanceof Error ? err.message : "Failed to rotate signature image."
      );
      setStatus("error");
    } finally {
      setIsRotating(false);
    }
  };

  const handleAnalyze = async () => {
    if (!item || !quality) {
      setErrorMessage("Please upload a signature image before analyzing.");
      setStatus("error");
      return;
    }

    setStatus("analyzing");
    setErrorMessage(null);
    setResult(null);
    try {
      const res = isMockMode
        ? await runMockSingleSignatureAnalysis(item, quality, scenario)
        : await callLiveSingleSignatureAnalysis(item);
      setResult(res);
      setStatus("done");
    } catch (err) {
      setErrorMessage(
        err instanceof Error ? err.message : "Signature analysis failed."
      );
      setStatus("error");
    }
  };

  const OutcomeIcon = result ? OUTCOME_STYLE[result.outcome].icon : HelpCircle;

  return (
    <section
      id="panel-signature"
      role="tabpanel"
      aria-labelledby="tab-signature"
      className="space-y-6"
    >
      <MockBadge isMock={isMockMode} />

      <div className="flex items-start gap-2.5 rounded-xl border border-slate-700 bg-slate-900/90 px-4 py-3 text-xs text-slate-200">
        <Scale
          className="mt-0.5 h-4 w-4 shrink-0 text-cyan-300"
          aria-hidden="true"
        />
        <p className="leading-relaxed">
          <strong className="text-slate-50">
            Experimental Single-Image Screening — Not Legal Authentication:
          </strong>{" "}
          Analyzes one uploaded signature image using static offline stroke cues
          (<em>Genuine-like</em>, <em>Forgery-like</em>, or{" "}
          <em>Inconclusive</em>). It does not verify signer identity against a
          reference, does not prove legal authenticity, and &ldquo;Forged&rdquo;
          does <strong>not</strong> mean AI-generated.
        </p>
      </div>

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        {/* Left: Single Signature Upload, Preview, Quality Check */}
        <div className="space-y-4 lg:col-span-6">
          <div className="rounded-2xl border border-slate-800 bg-slate-900/75 p-5">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div>
                <h2 className="text-base font-semibold text-slate-50">
                  1. Upload Signature Image
                </h2>
                <p className="text-xs text-slate-400">
                  One PNG, JPG/JPEG, or WebP signature crop up to 10 MB.
                  Ephemeral processing—never saved.
                </p>
              </div>
              {item && (
                <button
                  type="button"
                  onClick={clearUpload}
                  className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-xs font-medium text-slate-300 transition hover:border-rose-400/60 hover:text-rose-200 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-cyan-400"
                >
                  <Trash2 className="h-3.5 w-3.5" aria-hidden="true" />
                  Clear
                </button>
              )}
            </div>

            <div className="mt-4">
              {!item ? (
                <Dropzone
                  label="Upload one signature image to screen"
                  helperText="Crop cleanly around a single signature on a light, evenly lit background (160×64 px or larger)."
                  onFilesSelected={(files) => {
                    if (files[0]) void ingestFile(files[0]);
                  }}
                />
              ) : (
                <div className="space-y-3">
                  <div className="overflow-hidden rounded-xl border border-slate-700 bg-slate-950 p-2">
                    <img
                      src={item.previewUrl}
                      alt={`Uploaded signature preview: ${item.fileName}`}
                      className="max-h-60 w-full rounded-lg bg-white object-contain p-1"
                    />
                  </div>
                  <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-slate-300">
                    <span className="truncate font-mono">{item.fileName}</span>
                    <span className="text-slate-400">
                      {item.width}×{item.height} px ·{" "}
                      {formatBytes(item.fileSizeBytes)}
                    </span>
                  </div>
                  <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-slate-800 bg-slate-950/70 px-3 py-2">
                    <span className="text-[11px] text-slate-400">
                      Orientation adjustment:
                    </span>
                    <div className="flex flex-wrap items-center gap-2">
                      <button
                        type="button"
                        onClick={() => void handleRotate("ccw")}
                        disabled={isRotating || status === "analyzing"}
                        className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-900 px-2.5 py-1 text-xs font-medium text-slate-200 transition hover:border-cyan-400/60 hover:text-cyan-200 disabled:cursor-not-allowed disabled:opacity-50 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-cyan-400"
                      >
                        <RotateCcw className="h-3.5 w-3.5" aria-hidden="true" />
                        Rotate 90° Left
                      </button>
                      <button
                        type="button"
                        onClick={() => void handleRotate("cw")}
                        disabled={isRotating || status === "analyzing"}
                        className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-900 px-2.5 py-1 text-xs font-medium text-slate-200 transition hover:border-cyan-400/60 hover:text-cyan-200 disabled:cursor-not-allowed disabled:opacity-50 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-cyan-400"
                      >
                        <RotateCw className="h-3.5 w-3.5" aria-hidden="true" />
                        Rotate 90° Right
                      </button>
                    </div>
                  </div>
                  <Dropzone
                    compact
                    label="Replace signature image"
                    helperText="Drop or browse another signature image."
                    onFilesSelected={(files) => {
                      if (files[0]) void ingestFile(files[0]);
                    }}
                  />
                </div>
              )}
            </div>

            <div className="mt-4 flex flex-wrap items-center gap-2 border-t border-slate-800 pt-3">
              <span className="text-xs text-slate-400">Quick test inputs:</span>
              <button
                type="button"
                onClick={() => void handleLoadDemo("signature_query")}
                className="rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1 text-xs text-slate-200 transition hover:border-cyan-400/60 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-cyan-400"
              >
                Load sample signature
              </button>
              <button
                type="button"
                onClick={() => void handleLoadDemo("signature_degraded")}
                className="rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1 text-xs text-amber-200 transition hover:border-amber-400/60 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-cyan-400"
              >
                Load blurry / low-res sample
              </button>
            </div>
          </div>

          {quality && (
            <div className="rounded-2xl border border-slate-800 bg-slate-900/75 p-5">
              <div className="flex items-center justify-between gap-2">
                <h3 className="text-sm font-semibold text-slate-100">
                  Client-Side Image Quality Checks
                </h3>
                <span className="font-mono text-[11px] text-slate-400">
                  Blur var: {quality.blurScore.toFixed(0)} · Glare:{" "}
                  {(quality.glareRatio * 100).toFixed(0)}%
                </span>
              </div>

              {quality.warnings.length === 0 ? (
                <div className="mt-3 flex items-center gap-2 rounded-xl border border-emerald-500/30 bg-emerald-500/10 px-3.5 py-2.5 text-xs text-emerald-200">
                  <CheckCircle2
                    className="h-4 w-4 shrink-0 text-emerald-300"
                    aria-hidden="true"
                  />
                  <span>
                    No resolution, blur, glare, or framing warnings detected
                    locally.
                  </span>
                </div>
              ) : (
                <ul
                  className="mt-3 space-y-2.5"
                  aria-label="Signature image quality warnings"
                >
                  {quality.warnings.map((w) => (
                    <li
                      key={w.code}
                      className="rounded-xl border border-amber-400/40 bg-amber-500/10 p-3 text-xs"
                    >
                      <div className="flex items-center gap-2 font-semibold text-amber-200">
                        <AlertTriangle
                          className="h-4 w-4 shrink-0 text-amber-300"
                          aria-hidden="true"
                        />
                        <span>{w.label}</span>
                      </div>
                      <p className="mt-1 text-amber-100/90">{w.detail}</p>
                      {w.recommendation && (
                        <p className="mt-1 text-slate-300">
                          <strong className="text-slate-100">Tip:</strong>{" "}
                          {w.recommendation}
                        </p>
                      )}
                    </li>
                  ))}
                </ul>
              )}
            </div>
          )}
        </div>

        {/* Right: Controls, Loading/Error, Single-Image Result */}
        <div className="space-y-4 lg:col-span-6">
          <div className="rounded-2xl border border-slate-800 bg-slate-900/75 p-5">
            <h2 className="text-base font-semibold text-slate-50">
              2. Analyze Signature{" "}
              {isMockMode ? "(MOCK / DEMO)" : "(Live FastAPI)"}
            </h2>
            <p className="mt-1 text-xs text-slate-400">
              {isMockMode
                ? "Opt-in MOCK/DEMO simulator active. Switch to Live API in header for ConvNeXt-Tiny-SingleSignature-V2 inference."
                : "Sends image ephemerally to POST /api/v1/analyze-signature using palette-safe adaptive Otsu normalization on 224×224 canvas."}
            </p>

            {isMockMode && (
              <div className="mt-4">
                <label
                  htmlFor="single-sig-scenario"
                  className="block text-xs font-medium text-slate-300"
                >
                  Mock Demo Preset Scenario
                </label>
                <select
                  id="single-sig-scenario"
                  value={scenario}
                  onChange={(e) =>
                    setScenario(e.target.value as SingleSignatureScenario)
                  }
                  className="mt-1.5 w-full rounded-xl border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-slate-100 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-cyan-400"
                >
                  <option value="inconclusive">
                    Demo: Inconclusive (MOCK)
                  </option>
                  <option value="genuine_like">
                    Demo: Genuine-like (MOCK)
                  </option>
                  <option value="forgery_like">
                    Demo: Forgery-like (MOCK)
                  </option>
                  <option value="simulated_error">
                    Demo: Simulate Error State
                  </option>
                </select>
              </div>
            )}

            {quality && quality.warnings.length > 0 && (
              <div
                role="status"
                className="mt-4 rounded-xl border border-amber-400/40 bg-amber-500/10 p-3 text-xs text-amber-100"
              >
                <div className="flex items-center gap-2 font-semibold text-amber-200">
                  <AlertTriangle
                    className="h-4 w-4 shrink-0 text-amber-300"
                    aria-hidden="true"
                  />
                  <span>
                    {quality.warnings.length} local quality warning(s) detected
                  </span>
                </div>
                <p className="mt-1 text-amber-100/90">
                  {quality.warnings.map((w) => w.label).join(" · ")}. Low
                  image quality increases uncertainty and may produce an
                  Inconclusive result.
                </p>
              </div>
            )}

            <button
              type="button"
              onClick={() => void handleAnalyze()}
              disabled={!item || isRotating || status === "analyzing"}
              className="mt-4 inline-flex w-full items-center justify-center gap-2 rounded-xl bg-cyan-500 px-4 py-3 text-sm font-semibold text-slate-950 transition hover:bg-cyan-400 disabled:cursor-not-allowed disabled:bg-slate-800 disabled:text-slate-500 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-cyan-300"
            >
              {status === "analyzing" ? (
                <>
                  <Loader2 className="h-4 w-4 animate-spin" aria-hidden="true" />
                  {isMockMode
                    ? "Running Mock Check..."
                    : "Running Live Single-Signature Analysis..."}
                </>
              ) : (
                <>
                  <FileSignature className="h-4 w-4" aria-hidden="true" />
                  {isMockMode
                    ? "Analyze Signature (MOCK / DEMO)"
                    : "Analyze Signature"}
                </>
              )}
            </button>

            <div aria-live="polite" className="mt-4">
              {status === "error" && errorMessage && (
                <div
                  role="alert"
                  className="space-y-2 rounded-xl border border-rose-500/40 bg-rose-500/10 p-3.5 text-xs text-rose-100"
                >
                  <div className="flex items-start gap-2.5">
                    <AlertCircle
                      className="mt-0.5 h-4 w-4 shrink-0 text-rose-300"
                      aria-hidden="true"
                    />
                    <div>
                      <p className="font-semibold text-rose-200">
                        Inference / Validation Error
                      </p>
                      <p className="mt-0.5">{errorMessage}</p>
                    </div>
                  </div>
                  {!isMockMode && (
                    <button
                      type="button"
                      onClick={onSwitchToMock}
                      className="rounded-lg border border-amber-400/50 bg-amber-500/15 px-2.5 py-1 text-[11px] font-medium text-amber-200 transition hover:bg-amber-500/25 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-cyan-400"
                    >
                      Switch explicitly to Opt-In MOCK / DEMO Mode
                    </button>
                  )}
                </div>
              )}

              {status === "idle" && !result && (
                <div className="rounded-xl border border-slate-800 bg-slate-950/60 p-4 text-xs text-slate-400">
                  {item
                    ? "Signature image loaded and quality-checked. Click Analyze Signature to run screening."
                    : "Upload one signature image or load a sample on the left to begin."}
                </div>
              )}

              {status === "done" && result && (
                <motion.div
                  initial={{ opacity: 0, y: 8 }}
                  animate={{ opacity: 1, y: 0 }}
                  className={`space-y-4 rounded-2xl border bg-slate-950/90 p-4 ${OUTCOME_STYLE[result.outcome].border}`}
                >
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <MockBadge compact isMock={result.isMock} />
                    <span className="font-mono text-[11px] text-slate-400">
                      {result.modelName} ({result.modelVersion})
                    </span>
                  </div>

                  <div className="flex flex-wrap items-center gap-2.5">
                    <span
                      className={`inline-flex items-center gap-1.5 rounded-lg border px-2.5 py-1 text-xs font-semibold ${OUTCOME_STYLE[result.outcome].badge}`}
                    >
                      <OutcomeIcon className="h-4 w-4" aria-hidden="true" />
                      {OUTCOME_STYLE[result.outcome].text}
                      {result.isMock ? " (MOCK)" : ""}
                    </span>
                    <span className="font-mono text-xs text-slate-400">
                      Confidence: {result.confidenceLabel} (±
                      {(result.uncertaintyMargin * 100).toFixed(0)}%)
                    </span>
                  </div>

                  <div className="space-y-2.5 rounded-xl border border-slate-800/80 bg-slate-900/50 p-3">
                    <div className="flex flex-wrap items-center justify-between gap-1.5">
                      <p className="text-[11px] font-semibold uppercase tracking-wider text-slate-400">
                        {result.scoresAreCalibrated
                          ? "CEDAR-Calibrated Probability Estimates"
                          : "Model Scores (Experimental — Not Calibrated Probabilities)"}
                      </p>
                      {result.scoresAreCalibrated &&
                        typeof result.calibrationEceTest === "number" && (
                          <span className="font-mono text-[10px] text-slate-400">
                            Test ECE: {result.calibrationEceTest.toFixed(4)}
                            {typeof result.calibrationBrierTest === "number"
                              ? ` · Brier: ${result.calibrationBrierTest.toFixed(4)}`
                              : ""}
                          </span>
                        )}
                    </div>

                    <div>
                      <div className="flex justify-between text-xs text-slate-300">
                        <span>
                          {result.scoresAreCalibrated
                            ? "Estimated Genuine Probability"
                            : "Estimated Genuine Score"}
                        </span>
                        <span className="font-mono">
                          {(result.genuineScore * 100).toFixed(1)}% ±
                          {(result.uncertaintyMargin * 100).toFixed(0)}%
                        </span>
                      </div>
                      <div className="mt-1 h-2.5 overflow-hidden rounded-full bg-slate-800">
                        <div
                          className="h-full rounded-full bg-emerald-400 transition-all"
                          style={{ width: `${result.genuineScore * 100}%` }}
                        />
                      </div>
                    </div>

                    <div>
                      <div className="flex justify-between text-xs text-slate-300">
                        <span>
                          {result.scoresAreCalibrated
                            ? "Estimated Forged Probability (Human Forgery)"
                            : "Estimated Forged Score (Human Forgery)"}
                        </span>
                        <span className="font-mono">
                          {(result.forgedScore * 100).toFixed(1)}% ±
                          {(result.uncertaintyMargin * 100).toFixed(0)}%
                        </span>
                      </div>
                      <div className="mt-1 h-2.5 overflow-hidden rounded-full bg-slate-800">
                        <div
                          className="h-full rounded-full bg-rose-400 transition-all"
                          style={{ width: `${result.forgedScore * 100}%` }}
                        />
                      </div>
                    </div>
                  </div>

                  {result.qualityWarnings.length > 0 && (
                    <div className="rounded-xl border border-amber-400/40 bg-amber-500/10 p-3 text-xs text-amber-100">
                      <p className="font-semibold text-amber-200">
                        Server Image Quality Warnings
                      </p>
                      <ul className="mt-1 list-disc space-y-1 pl-4">
                        {result.qualityWarnings.map((w, i) => (
                          <li key={`${w.code}-${i}`}>
                            <strong>{w.label}:</strong> {w.detail}
                          </li>
                        ))}
                      </ul>
                    </div>
                  )}

                  {result.notes.length > 0 && (
                    <ul className="list-disc space-y-1 pl-4 text-xs text-slate-300">
                      {result.notes.map((n, i) => (
                        <li key={i}>{n}</li>
                      ))}
                    </ul>
                  )}

                  {result.limitations.length > 0 && (
                    <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-3 text-[11px] text-slate-300">
                      <p className="font-semibold text-slate-200">
                        Model Limitations
                      </p>
                      <ul className="mt-1 list-disc space-y-1 pl-4">
                        {result.limitations.map((lim, i) => (
                          <li key={i}>{lim}</li>
                        ))}
                      </ul>
                    </div>
                  )}

                  <p className="rounded-xl border border-amber-400/30 bg-amber-500/10 p-2.5 text-[11px] leading-relaxed text-amber-100">
                    {result.legalDisclaimer}
                  </p>
                </motion.div>
              )}
            </div>
          </div>
        </div>
      </div>
    </section>
  );
}
