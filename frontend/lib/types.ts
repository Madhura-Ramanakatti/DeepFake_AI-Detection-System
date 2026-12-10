export type DetectionMode = "handwriting" | "signature";

export type InferenceSourceMode = "live" | "mock";

export type QualityWarningCode =
  | "wrong_orientation"
  | "multi_line_crop"
  | "blur"
  | "glare"
  | "low_resolution"
  | "poor_crop";

export interface QualityWarning {
  code: QualityWarningCode | string;
  label: string;
  severity?: "warning" | "caution";
  detail: string;
  recommendation?: string;
}

export interface ImageQualityReport {
  width: number;
  height: number;
  blurScore: number;
  glareRatio: number;
  borderInkRatio: number;
  inkCoverage: number;
  warnings: QualityWarning[];
}

export interface UploadedImageItem {
  id: string;
  file: File;
  fileName: string;
  fileSizeBytes: number;
  mimeType: string;
  previewUrl: string;
  width: number;
  height: number;
  isDemoSyntheticAsset?: boolean;
}

export type HandwritingScenario =
  | "auto"
  | "human_estimate"
  | "synthetic_estimate"
  | "uncertain_estimate"
  | "simulated_error";

export interface HandwritingAnalysisResult {
  isMock: boolean;
  modelName: string;
  modelVersion: string;
  classification: "human_written" | "synthetic_ai" | "uncertain";
  headline: string;
  humanProbability: number;
  syntheticProbability: number;
  uncertaintyMargin: number;
  confidenceLabel: string;
  qualityWarnings: QualityWarning[];
  notes: string[];
  limitations: string[];
  disclaimer: string;
}

export type SignatureOutcome =
  | "likely_genuine"
  | "possible_forgery"
  | "inconclusive";

export type SignatureScenario =
  | "auto"
  | "likely_genuine"
  | "possible_forgery"
  | "inconclusive"
  | "simulated_error";

export interface ReferenceComparisonScore {
  referenceId: string;
  referenceName: string;
  similarityScore: number;
  distanceScore: number;
}

export interface SignatureComparisonResult {
  isMock: boolean;
  modelName: string;
  modelVersion: string;
  outcome: SignatureOutcome;
  headline: string;
  meanSimilarity: number;
  meanDistance?: number;
  uncertaintyBand: string;
  referenceScores: ReferenceComparisonScore[];
  explanation: string;
  limitations: string[];
  legalDisclaimer: string;
}

export type SingleSignatureOutcome =
  | "genuine_like"
  | "forgery_like"
  | "inconclusive";

export type SingleSignatureScenario =
  | "inconclusive"
  | "genuine_like"
  | "forgery_like"
  | "simulated_error";

export interface SingleSignatureAnalysisResult {
  isMock: boolean;
  modelName: string;
  modelVersion: string;
  outcome: SingleSignatureOutcome;
  headline: string;
  genuineScore: number;
  forgedScore: number;
  scoresAreCalibrated: boolean;
  scoreType: "model_scores" | "calibrated_probabilities";
  calibrationEceTest?: number;
  calibrationBrierTest?: number;
  operatingThreshold: number;
  uncertaintyMargin: number;
  confidenceLabel: string;
  qualityWarnings: QualityWarning[];
  notes: string[];
  limitations: string[];
  legalDisclaimer: string;
}

export interface BackendHealthStatus {
  reachable: boolean;
  status: "ok" | "degraded" | "offline";
  device?: string;
  handwritingModelReady: boolean;
  handwritingModelVersion?: string | null;
  signatureModelReady: boolean;
  signatureModelVersion?: string | null;
  error?: string;
}
