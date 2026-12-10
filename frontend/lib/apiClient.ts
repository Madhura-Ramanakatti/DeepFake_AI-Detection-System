import type {
  BackendHealthStatus,
  HandwritingAnalysisResult,
  SignatureComparisonResult,
  SingleSignatureAnalysisResult,
  UploadedImageItem,
} from "./types";

export const API_BASE_URL =
  process.env.NEXT_PUBLIC_API_BASE_URL ?? "http://127.0.0.1:8000";

function extractErrorMessage(payload: unknown, fallback: string): string {
  if (!payload || typeof payload !== "object") return fallback;
  const p = payload as Record<string, unknown>;
  if (typeof p.detail === "string") return p.detail;
  if (p.detail && typeof p.detail === "object") {
    const d = p.detail as Record<string, unknown>;
    const code = typeof d.error_code === "string" ? `[${d.error_code}] ` : "";
    const msg = typeof d.message === "string" ? d.message : fallback;
    return `${code}${msg}`;
  }
  return fallback;
}

export async function fetchBackendHealth(): Promise<BackendHealthStatus> {
  try {
    const res = await fetch(`${API_BASE_URL}/api/v1/health`, {
      method: "GET",
      cache: "no-store",
    });
    if (!res.ok) {
      return {
        reachable: true,
        status: "degraded",
        handwritingModelReady: false,
        signatureModelReady: false,
        error: `Health endpoint returned HTTP ${res.status}`,
      };
    }
    const data = (await res.json()) as Record<string, unknown>;
    return {
      reachable: true,
      status: data.status === "ok" ? "ok" : "degraded",
      device: typeof data.device === "string" ? data.device : undefined,
      handwritingModelReady: Boolean(data.handwriting_model_ready),
      handwritingModelVersion:
        typeof data.handwriting_model_version === "string"
          ? data.handwriting_model_version
          : null,
      signatureModelReady: Boolean(data.signature_model_ready),
      signatureModelVersion:
        typeof data.signature_model_version === "string"
          ? data.signature_model_version
          : null,
    };
  } catch (err) {
    return {
      reachable: false,
      status: "offline",
      handwritingModelReady: false,
      signatureModelReady: false,
      error:
        err instanceof Error
          ? err.message
          : "Could not reach FastAPI backend.",
    };
  }
}

export async function callLiveHandwritingAnalysis(
  item: UploadedImageItem
): Promise<HandwritingAnalysisResult> {
  const formData = new FormData();
  formData.append("image", item.file, item.fileName);

  let res: Response;
  try {
    res = await fetch(`${API_BASE_URL}/api/v1/analyze-handwriting`, {
      method: "POST",
      body: formData,
    });
  } catch (err) {
    throw new Error(
      `Failed to reach FastAPI backend at ${API_BASE_URL}: ${
        err instanceof Error ? err.message : "network error"
      }. Real inference was NOT substituted with mock data.`
    );
  }

  const payload = await res.json().catch(() => null);
  if (!res.ok) {
    throw new Error(
      extractErrorMessage(
        payload,
        `Backend error (HTTP ${res.status}). Real inference failed.`
      )
    );
  }

  const d = payload as Record<string, unknown>;
  return {
    isMock: Boolean(d.is_mock),
    modelName: String(d.model_name),
    modelVersion: String(d.model_version),
    classification: d.classification as HandwritingAnalysisResult["classification"],
    headline: String(d.headline),
    humanProbability: Number(d.human_probability),
    syntheticProbability: Number(d.synthetic_probability),
    uncertaintyMargin: Number(d.uncertainty_margin),
    confidenceLabel: String(d.confidence_label),
    qualityWarnings: Array.isArray(d.quality_warnings)
      ? (d.quality_warnings as HandwritingAnalysisResult["qualityWarnings"])
      : [],
    notes: Array.isArray(d.notes) ? d.notes.map(String) : [],
    limitations: Array.isArray(d.limitations) ? d.limitations.map(String) : [],
    disclaimer: String(d.disclaimer),
  };
}

export async function callLiveSignatureComparison(
  references: UploadedImageItem[],
  query: UploadedImageItem
): Promise<SignatureComparisonResult> {
  const formData = new FormData();
  formData.append("query", query.file, query.fileName);
  for (const ref of references) {
    formData.append("references", ref.file, ref.fileName);
  }

  let res: Response;
  try {
    res = await fetch(`${API_BASE_URL}/api/v1/compare-signatures`, {
      method: "POST",
      body: formData,
    });
  } catch (err) {
    throw new Error(
      `Failed to reach FastAPI backend at ${API_BASE_URL}: ${
        err instanceof Error ? err.message : "network error"
      }. Real inference was NOT substituted with mock data.`
    );
  }

  const payload = await res.json().catch(() => null);
  if (!res.ok) {
    throw new Error(
      extractErrorMessage(
        payload,
        `Backend error (HTTP ${res.status}). Real signature comparison failed.`
      )
    );
  }

  const d = payload as Record<string, unknown>;
  const rawScores = Array.isArray(d.reference_scores)
    ? (d.reference_scores as Array<Record<string, unknown>>)
    : [];

  return {
    isMock: Boolean(d.is_mock),
    modelName: String(d.model_name),
    modelVersion: String(d.model_version),
    outcome: d.outcome as SignatureComparisonResult["outcome"],
    headline: String(d.headline),
    meanSimilarity: Number(d.mean_similarity),
    meanDistance:
      typeof d.mean_distance === "number" ? d.mean_distance : undefined,
    uncertaintyBand: String(d.uncertainty_band),
    referenceScores: rawScores.map((rs, idx) => ({
      referenceId: `${idx}-${String(rs.reference_name ?? "ref")}`,
      referenceName: String(rs.reference_name ?? `Reference #${idx + 1}`),
      similarityScore: Number(rs.similarity_score),
      distanceScore: Number(rs.distance_score),
    })),
    explanation: String(d.explanation),
    limitations: Array.isArray(d.limitations) ? d.limitations.map(String) : [],
    legalDisclaimer: String(d.legal_disclaimer),
  };
}

export async function callLiveSingleSignatureAnalysis(
  item: UploadedImageItem
): Promise<SingleSignatureAnalysisResult> {
  const formData = new FormData();
  formData.append("image", item.file, item.fileName);

  let res: Response;
  try {
    res = await fetch(`${API_BASE_URL}/api/v1/analyze-signature`, {
      method: "POST",
      body: formData,
    });
  } catch (err) {
    throw new Error(
      `Failed to reach FastAPI backend at ${API_BASE_URL}: ${
        err instanceof Error ? err.message : "network error"
      }. Real inference was NOT substituted with mock data.`
    );
  }

  const payload = await res.json().catch(() => null);
  if (!res.ok) {
    throw new Error(
      extractErrorMessage(
        payload,
        `Backend error (HTTP ${res.status}). Real signature analysis failed.`
      )
    );
  }

  const d = payload as Record<string, unknown>;
  return {
    isMock: Boolean(d.is_mock),
    modelName: String(d.model_name),
    modelVersion: String(d.model_version),
    outcome: d.outcome as SingleSignatureAnalysisResult["outcome"],
    headline: String(d.headline),
    genuineScore: Number(d.genuine_score),
    forgedScore: Number(d.forged_score),
    scoresAreCalibrated: Boolean(d.scores_are_calibrated),
    scoreType:
      d.score_type === "calibrated_probabilities"
        ? "calibrated_probabilities"
        : "model_scores",
    calibrationEceTest:
      typeof d.calibration_ece_test === "number"
        ? d.calibration_ece_test
        : undefined,
    calibrationBrierTest:
      typeof d.calibration_brier_test === "number"
        ? d.calibration_brier_test
        : undefined,
    operatingThreshold: Number(d.operating_threshold ?? 0.6465),
    uncertaintyMargin: Number(d.uncertainty_margin),
    confidenceLabel: String(d.confidence_label),
    qualityWarnings: Array.isArray(d.quality_warnings)
      ? (d.quality_warnings as SingleSignatureAnalysisResult["qualityWarnings"])
      : [],
    notes: Array.isArray(d.notes) ? d.notes.map(String) : [],
    limitations: Array.isArray(d.limitations) ? d.limitations.map(String) : [],
    legalDisclaimer: String(d.legal_disclaimer),
  };
}
