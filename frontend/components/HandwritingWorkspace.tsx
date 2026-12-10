"use client";

import { useEffect, useState } from "react";
import { motion } from "framer-motion";
import {
  AlertCircle,
  AlertTriangle,
  CheckCircle2,
  Loader2,
  RotateCcw,
  RotateCw,
  Sparkles,
  Trash2,
} from "lucide-react";
import { callLiveHandwritingAnalysis } from "../lib/apiClient";
import { createDemoImageFile } from "../lib/demoAssets";
import {
  analyzeHandwritingImageQuality,
  fileToUploadedImageItem,
  formatBytes,
  rotateUploadedImage,
} from "../lib/imageQuality";
import { runMockHandwritingAnalysis } from "../lib/mockInference";
import type {
  HandwritingAnalysisResult,
  HandwritingScenario,
  ImageQualityReport,
  InferenceSourceMode,
  UploadedImageItem,
} from "../lib/types";
import { Dropzone } from "./Dropzone";
import { MockBadge } from "./MockBadge";

interface HandwritingWorkspaceProps {
  inferenceMode: InferenceSourceMode;
  onSwitchToMock: () => void;
}

export function HandwritingWorkspace({
  inferenceMode,
  onSwitchToMock,
}: HandwritingWorkspaceProps) {
  const [item, setItem] = useState<UploadedImageItem | null>(null);
  const [quality, setQuality] = useState<ImageQualityReport | null>(null);
  const [scenario, setScenario] = useState<HandwritingScenario>("auto");
  const [status, setStatus] = useState<
    "idle" | "analyzing" | "error" | "done"
  >("idle");
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [result, setResult] = useState<HandwritingAnalysisResult | null>(null);
  const [isRotating, setIsRotating] = useState(false);

  const isMockMode = inferenceMode === "mock";

  useEffect(() => {
    return () => {
      if (item) {
        URL.revokeObjectURL(item.previewUrl);
      }
    };
  }, [item]);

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
      const qReport = await analyzeHandwritingImageQuality(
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
        err instanceof Error ? err.message : "Failed to load selected image."
      );
      setStatus("error");
    }
  };

  const handleLoadDemo = async (
    kind: "handwriting_clean" | "handwriting_degraded"
  ) => {
    try {
      const demoFile = await createDemoImageFile(kind);
      await ingestFile(demoFile, { isDemoSyntheticAsset: true });
    } catch (err) {
      setErrorMessage(
        err instanceof Error ? err.message : "Failed to generate demo image."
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
      const qReport = await analyzeHandwritingImageQuality(
        rotated.previewUrl,
        rotated.width,
        rotated.height
      );
      URL.revokeObjectURL(item.previewUrl);
      setItem(rotated);
      setQuality(qReport);
    } catch (err) {
      setErrorMessage(
        err instanceof Error ? err.message : "Failed to rotate uploaded image."
      );
      setStatus("error");
    } finally {
      setIsRotating(false);
    }
  };

  const handleAnalyze = async () => {
    if (!item || !quality) {
      setErrorMessage("Please upload a handwriting image before analyzing.");
      setStatus("error");
      return;
    }

    setStatus("analyzing");
    setErrorMessage(null);
    setResult(null);

    try {
      const res = isMockMode
        ? await runMockHandwritingAnalysis(item, quality, scenario)
        : await callLiveHandwritingAnalysis(item);
      setResult(res);
      setStatus("done");
    } catch (err) {
      setErrorMessage(
        err instanceof Error ? err.message : "Handwriting analysis failed."
      );
      setStatus("error");
    }
  };

  return (
    <section
      id="panel-handwriting"
      role="tabpanel"
      aria-labelledby="tab-handwriting"
      className="space-y-6"
    >
      <MockBadge isMock={isMockMode} />

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        {/* Left: Upload, Preview, Quality Check */}
        <div className="space-y-4 lg:col-span-6">
          <div className="rounded-2xl border border-slate-800 bg-slate-900/75 p-5">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div>
                <h2 className="text-base font-semibold text-slate-50">
                  1. Upload Handwriting Sample
                </h2>
                <p className="text-xs text-slate-400">
                  PNG, JPG/JPEG, or WebP up to 10 MB. Ephemeral processing—never
                  saved.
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
                  label="Upload a handwriting image to inspect"
                  helperText="Crop a single horizontal handwritten line (at least ~256×64 px) for best preprocessing alignment."
                  onFilesSelected={(files) => {
                    if (files[0]) void ingestFile(files[0]);
                  }}
                />
              ) : (
                <div className="space-y-3">
                  <div className="overflow-hidden rounded-xl border border-slate-700 bg-slate-950 p-2">
                    <img
                      src={item.previewUrl}
                      alt={`Uploaded handwriting preview: ${item.fileName}`}
                      className="max-h-60 w-full rounded-lg object-contain"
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
                    label="Replace handwriting image"
                    helperText="Drop another image or browse to replace the current sample."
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
                onClick={() => void handleLoadDemo("handwriting_clean")}
                className="rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1 text-xs text-slate-200 transition hover:border-cyan-400/60 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-cyan-400"
              >
                Load clean sample
              </button>
              <button
                type="button"
                onClick={() => void handleLoadDemo("handwriting_degraded")}
                className="rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1 text-xs text-amber-200 transition hover:border-amber-400/60 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-cyan-400"
              >
                Load blurry / glare / poor-crop sample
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
                    No orientation, blur, glare, low-resolution, or crop
                    warnings detected locally.
                  </span>
                </div>
              ) : (
                <ul className="mt-3 space-y-2.5" aria-label="Image quality warnings">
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

        {/* Right: Controls, Loading/Error, Result */}
        <div className="space-y-4 lg:col-span-6">
          <div className="rounded-2xl border border-slate-800 bg-slate-900/75 p-5">
            <h2 className="text-base font-semibold text-slate-50">
              2. Run Handwriting Estimate{" "}
              {isMockMode ? "(MOCK / DEMO)" : "(Live FastAPI)"}
            </h2>
            <p className="mt-1 text-xs text-slate-400">
              {isMockMode
                ? "Opt-in MOCK/DEMO simulator active. Switch to Live API in header for ConvNeXt-Tiny inference."
                : "Sends image ephemerally to POST /api/v1/analyze-handwriting using shared training/inference preprocessing."}
            </p>

            {isMockMode && (
              <div className="mt-4">
                <label
                  htmlFor="hw-scenario"
                  className="block text-xs font-medium text-slate-300"
                >
                  Mock Demo Output Scenario
                </label>
                <select
                  id="hw-scenario"
                  value={scenario}
                  onChange={(e) =>
                    setScenario(e.target.value as HandwritingScenario)
                  }
                  className="mt-1.5 w-full rounded-xl border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-slate-100 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-cyan-400"
                >
                  <option value="auto">Auto (hash-based mock estimate)</option>
                  <option value="human_estimate">
                    Demo: Leans Human-Written (MOCK)
                  </option>
                  <option value="synthetic_estimate">
                    Demo: Leans Synthetic / AI-Generated (MOCK)
                  </option>
                  <option value="uncertain_estimate">
                    Demo: Uncertain / Borderline (MOCK)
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
                  {quality.warnings.map((w) => w.label).join(" · ")}. See Client-Side Image Quality Checks for details before running inference.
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
                    : "Running Live ConvNeXt-Tiny Inference..."}
                </>
              ) : (
                <>
                  <Sparkles className="h-4 w-4" aria-hidden="true" />
                  {isMockMode
                    ? "Analyze Handwriting (MOCK / DEMO)"
                    : "Analyze Handwriting"}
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
                    ? "Image loaded and quality-checked. Click Analyze Handwriting to run inference."
                    : "Upload an image or load a sample on the left to begin."}
                </div>
              )}

              {status === "done" && result && (
                <motion.div
                  initial={{ opacity: 0, y: 8 }}
                  animate={{ opacity: 1, y: 0 }}
                  className={`space-y-4 rounded-2xl border bg-slate-950/90 p-4 ${
                    result.isMock
                      ? "border-amber-400/40"
                      : "border-emerald-400/40"
                  }`}
                >
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <MockBadge compact isMock={result.isMock} />
                    <span className="font-mono text-[11px] text-slate-400">
                      {result.modelName} ({result.modelVersion})
                    </span>
                  </div>

                  <div>
                    <h3 className="text-lg font-bold text-slate-50">
                      {result.headline}
                    </h3>
                    <p className="mt-1 font-mono text-xs text-slate-400">
                      Uncertainty: ±{(result.uncertaintyMargin * 100).toFixed(0)}
                      % ({result.confidenceLabel})
                    </p>
                    <p className="mt-1 text-xs text-amber-200">
                      {result.disclaimer}
                    </p>
                  </div>

                  <div className="space-y-2.5">
                    <div>
                      <div className="flex justify-between text-xs text-slate-300">
                        <span>Human-Written Estimate</span>
                        <span className="font-mono">
                          {(result.humanProbability * 100).toFixed(1)}% ±
                          {(result.uncertaintyMargin * 100).toFixed(0)}%
                        </span>
                      </div>
                      <div className="mt-1 h-2.5 overflow-hidden rounded-full bg-slate-800">
                        <div
                          className="h-full rounded-full bg-cyan-400 transition-all"
                          style={{ width: `${result.humanProbability * 100}%` }}
                        />
                      </div>
                    </div>

                    <div>
                      <div className="flex justify-between text-xs text-slate-300">
                        <span>Synthetic / AI-Generated Estimate</span>
                        <span className="font-mono">
                          {(result.syntheticProbability * 100).toFixed(1)}% ±
                          {(result.uncertaintyMargin * 100).toFixed(0)}%
                        </span>
                      </div>
                      <div className="mt-1 h-2.5 overflow-hidden rounded-full bg-slate-800">
                        <div
                          className="h-full rounded-full bg-amber-400 transition-all"
                          style={{
                            width: `${result.syntheticProbability * 100}%`,
                          }}
                        />
                      </div>
                    </div>
                  </div>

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
                </motion.div>
              )}
            </div>
          </div>
        </div>
      </div>
    </section>
  );
}
