"use client";

import { Suspense } from "react";
import { useSearchParams } from "next/navigation";
import { AnalysisWorkspace } from "../../components/AnalysisWorkspace";
import type { DetectionMode } from "../../lib/types";

function AnalyzePageInner() {
  const searchParams = useSearchParams();
  const modeParam = searchParams.get("mode");
  const initialMode: DetectionMode =
    modeParam === "signature" ? "signature" : "handwriting";

  return <AnalysisWorkspace initialMode={initialMode} />;
}

export default function AnalyzePage() {
  return (
    <Suspense fallback={<AnalysisWorkspace initialMode="handwriting" />}>
      <AnalyzePageInner />
    </Suspense>
  );
}
