"use client";

import { useCallback, useEffect, useState } from "react";
import { MotionConfig } from "framer-motion";
import { Header } from "./Header";
import { HandwritingWorkspace } from "./HandwritingWorkspace";
import { ModeTabs } from "./ModeTabs";
import { PrivacyPanel } from "./PrivacyPanel";
import { SignatureWorkspace } from "./SignatureWorkspace";
import { fetchBackendHealth } from "../lib/apiClient";
import type {
  BackendHealthStatus,
  DetectionMode,
  InferenceSourceMode,
} from "../lib/types";

interface AnalysisWorkspaceProps {
  initialMode?: DetectionMode;
}

export function AnalysisWorkspace({
  initialMode = "handwriting",
}: AnalysisWorkspaceProps) {
  const [mode, setMode] = useState<DetectionMode>(initialMode);
  const [inferenceMode, setInferenceMode] =
    useState<InferenceSourceMode>("live");
  const [privacyOpen, setPrivacyOpen] = useState(false);
  const [health, setHealth] = useState<BackendHealthStatus>({
    reachable: false,
    status: "offline",
    handwritingModelReady: false,
    signatureModelReady: false,
  });

  useEffect(() => {
    setMode(initialMode);
  }, [initialMode]);

  const refreshHealth = useCallback(async () => {
    const h = await fetchBackendHealth();
    setHealth(h);
  }, []);

  useEffect(() => {
    void refreshHealth();
  }, [refreshHealth]);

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

        <main className="mx-auto w-full max-w-6xl flex-1 px-4 py-6 sm:px-6 lg:px-8">
          <div className="mb-6">
            <ModeTabs mode={mode} onChange={setMode} />
          </div>

          {mode === "handwriting" ? (
            <HandwritingWorkspace
              inferenceMode={inferenceMode}
              onSwitchToMock={() => setInferenceMode("mock")}
            />
          ) : (
            <SignatureWorkspace
              inferenceMode={inferenceMode}
              onSwitchToMock={() => setInferenceMode("mock")}
            />
          )}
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
