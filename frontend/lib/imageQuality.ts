import type {
  ImageQualityReport,
  QualityWarning,
  UploadedImageItem,
} from "./types";

export const ALLOWED_IMAGE_MIME_TYPES = [
  "image/png",
  "image/jpeg",
  "image/webp",
] as const;

export const MAX_IMAGE_FILE_BYTES = 10 * 1024 * 1024; // 10 MB

export function validateImageFile(file: File): string | null {
  if (
    !ALLOWED_IMAGE_MIME_TYPES.includes(
      file.type as (typeof ALLOWED_IMAGE_MIME_TYPES)[number]
    )
  ) {
    return `Unsupported file type (${file.type || "unknown"}). Please upload a PNG, JPG/JPEG, or WebP image.`;
  }
  if (file.size === 0) {
    return "The selected file is empty (0 bytes).";
  }
  if (file.size > MAX_IMAGE_FILE_BYTES) {
    return `File exceeds the 10 MB limit (${(file.size / (1024 * 1024)).toFixed(1)} MB).`;
  }
  return null;
}

export function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

export async function loadImageElement(src: string): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => resolve(img);
    img.onerror = () =>
      reject(new Error("Could not decode image. The file may be corrupted."));
    img.src = src;
  });
}

export async function fileToUploadedImageItem(
  file: File,
  options?: { isDemoSyntheticAsset?: boolean }
): Promise<UploadedImageItem> {
  const err = validateImageFile(file);
  if (err) {
    throw new Error(err);
  }
  const previewUrl = URL.createObjectURL(file);
  try {
    const img = await loadImageElement(previewUrl);
    if (img.naturalWidth < 16 || img.naturalHeight < 16) {
      throw new Error(
        `Image dimensions (${img.naturalWidth}x${img.naturalHeight}px) are too small to inspect.`
      );
    }
    return {
      id: `${Date.now()}-${Math.random().toString(36).slice(2, 8)}`,
      file,
      fileName: file.name,
      fileSizeBytes: file.size,
      mimeType: file.type,
      previewUrl,
      width: img.naturalWidth,
      height: img.naturalHeight,
      isDemoSyntheticAsset: options?.isDemoSyntheticAsset ?? false,
    };
  } catch (e) {
    URL.revokeObjectURL(previewUrl);
    throw e;
  }
}

export async function rotateUploadedImage(
  item: UploadedImageItem,
  direction: "ccw" | "cw"
): Promise<UploadedImageItem> {
  const img = await loadImageElement(item.previewUrl);
  const canvas = document.createElement("canvas");
  canvas.width = img.naturalHeight;
  canvas.height = img.naturalWidth;
  const ctx = canvas.getContext("2d");
  if (!ctx) {
    throw new Error("Browser 2D canvas unavailable for image rotation.");
  }

  ctx.translate(canvas.width / 2, canvas.height / 2);
  ctx.rotate(direction === "cw" ? Math.PI / 2 : -Math.PI / 2);
  ctx.drawImage(img, -img.naturalWidth / 2, -img.naturalHeight / 2);

  const blob = await new Promise<Blob>((resolve, reject) => {
    canvas.toBlob(
      (b) => (b ? resolve(b) : reject(new Error("Failed to encode rotated PNG."))),
      "image/png"
    );
  });

  const baseName = item.fileName.replace(/\.[^.]+$/, "");
  const rotatedName = baseName.endsWith("_rotated")
    ? `${baseName}.png`
    : `${baseName}_rotated.png`;
  const rotatedFile = new File([blob], rotatedName, { type: "image/png" });
  return fileToUploadedImageItem(rotatedFile, {
    isDemoSyntheticAsset: item.isDemoSyntheticAsset,
  });
}

/**
 * Computes lightweight client-side image quality heuristics on a downscaled
 * browser canvas: resolution, Laplacian blur variance, highlight glare ratio,
 * and edge-border ink clipping / poor crop detection.
 * All processing stays in browser memory.
 */
export async function analyzeHandwritingImageQuality(
  previewUrl: string,
  originalWidth: number,
  originalHeight: number
): Promise<ImageQualityReport> {
  const img = await loadImageElement(previewUrl);

  const maxSide = 360;
  const scale = Math.min(1, maxSide / Math.max(originalWidth, originalHeight));
  const w = Math.max(24, Math.round(originalWidth * scale));
  const h = Math.max(24, Math.round(originalHeight * scale));

  const canvas = document.createElement("canvas");
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  if (!ctx) {
    throw new Error("Browser 2D canvas unavailable for quality pre-check.");
  }
  ctx.drawImage(img, 0, 0, w, h);
  const { data } = ctx.getImageData(0, 0, w, h);

  const totalPixels = w * h;
  const gray = new Float32Array(totalPixels);
  let glarePixels = 0;
  let darkInkPixels = 0;
  let shadePixels = 0;
  const paperValues: number[] = [];

  for (let i = 0; i < totalPixels; i++) {
    const idx = i * 4;
    const r = data[idx];
    const g = data[idx + 1];
    const b = data[idx + 2];
    const lum = 0.299 * r + 0.587 * g + 0.114 * b;
    gray[i] = lum;

    // Clipped near-white glare with very low chroma variance across channels
    const spread = Math.max(r, g, b) - Math.min(r, g, b);
    if (lum >= 248 && spread <= 6) {
      glarePixels++;
    }
    if (lum < 170) {
      darkInkPixels++;
    } else {
      paperValues.push(lum);
      if (lum >= 140 && lum < 225) {
        shadePixels++;
      }
    }
  }

  // Compute Laplacian variance on interior pixels as a sharpness proxy
  let lapSum = 0;
  let lapSqSum = 0;
  let lapCount = 0;
  for (let y = 1; y < h - 1; y++) {
    for (let x = 1; x < w - 1; x++) {
      const idx = y * w + x;
      const lap =
        gray[idx - 1] +
        gray[idx + 1] +
        gray[idx - w] +
        gray[idx + w] -
        4 * gray[idx];
      lapSum += lap;
      lapSqSum += lap * lap;
      lapCount++;
    }
  }
  const lapMean = lapCount > 0 ? lapSum / lapCount : 0;
  const blurScore =
    lapCount > 0 ? Math.max(0, lapSqSum / lapCount - lapMean * lapMean) : 0;

  // Check if dark ink touches outer 4% border (cropped strokes)
  const marginX = Math.max(2, Math.round(w * 0.04));
  const marginY = Math.max(2, Math.round(h * 0.06));
  let borderPixels = 0;
  let borderInk = 0;
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const onBorder =
        x < marginX || x >= w - marginX || y < marginY || y >= h - marginY;
      if (!onBorder) continue;
      borderPixels++;
      if (gray[y * w + x] < 165) {
        borderInk++;
      }
    }
  }

  const glareRatio = glarePixels / totalPixels;
  const inkCoverage = darkInkPixels / totalPixels;
  const borderInkRatio = borderPixels > 0 ? borderInk / borderPixels : 0;
  const paperShadeRatio = shadePixels / totalPixels;
  let paperSpread = 0;
  if (paperValues.length > 0) {
    paperValues.sort((a, b) => a - b);
    const p10 = paperValues[Math.floor(paperValues.length * 0.1)];
    const p90 = paperValues[Math.min(paperValues.length - 1, Math.floor(paperValues.length * 0.9))];
    paperSpread = p90 - p10;
  }

  const warnings: QualityWarning[] = [];

  if (originalHeight > originalWidth * 1.25) {
    warnings.push({
      code: "wrong_orientation",
      label: "Portrait / Sideways Orientation",
      severity: "warning",
      detail: `Image is taller than wide (${originalWidth}×${originalHeight} px). Sideways handwriting or vertical strips compress severely when normalized onto the 128×384 horizontal canvas.`,
      recommendation:
        "Use Rotate 90° Left / Right so handwritten lines run horizontally from left to right.",
    });
  } else if (
    originalWidth / Math.max(1, originalHeight) < 1.8 &&
    originalHeight >= 180
  ) {
    warnings.push({
      code: "multi_line_crop",
      label: "Tall / Multi-Line Crop Risk",
      severity: "caution",
      detail: `Tall crop aspect (${originalWidth}×${originalHeight} px) suggests multiple stacked text lines or extra notebook margins.`,
      recommendation:
        "Crop closely around a single horizontal handwritten line (256+ px wide, 64+ px tall) before analyzing.",
    });
  }

  if (originalWidth < 256 || originalHeight < 64) {
    warnings.push({
      code: "low_resolution",
      label: "Low Resolution",
      severity: "warning",
      detail: `Image is ${originalWidth}×${originalHeight} px. Fine stroke edges and synthesis artifacts can be lost below ~256×64 px.`,
      recommendation:
        "Upload a sharper scan or closer photo with at least 256 px width and 64+ px line height.",
    });
  }

  if (blurScore < 180) {
    warnings.push({
      code: "blur",
      label: "Possible Motion / Focus Blur",
      severity: "warning",
      detail: `Measured edge sharpness score is low (${blurScore.toFixed(0)}). Out-of-focus captures can mimic smooth synthetic strokes.`,
      recommendation:
        "Capture a steady, in-focus photo or use a flatbed scan before relying on any future model estimate.",
    });
  }

  // Distinguish uniform bright paper vs uneven glare/shadow gradients
  if (
    glareRatio > 0.1 &&
    glareRatio < 0.85 &&
    inkCoverage < 0.25 &&
    paperShadeRatio >= 0.12 &&
    paperSpread >= 28
  ) {
    warnings.push({
      code: "glare",
      label: "Uneven Lighting / Glare Risk",
      severity: "caution",
      detail: `${(glareRatio * 100).toFixed(0)}% of pixels are near-clipped highlights alongside shaded regions (paper spread ${paperSpread.toFixed(0)}), which can wash out pen strokes.`,
      recommendation:
        "Use diffused indirect lighting to eliminate glossy reflections or flash hotspots.",
    });
  }

  if (borderInkRatio > 0.08 || inkCoverage < 0.008) {
    warnings.push({
      code: "poor_crop",
      label: "Poor Crop / Framing",
      severity: "caution",
      detail:
        inkCoverage < 0.008
          ? "Very little foreground ink detected (<0.8%); the text region may occupy too little of the frame."
          : `Significant ink touches the outer image border (${(borderInkRatio * 100).toFixed(1)}%), indicating clipped ascenders/descenders or extraneous margins.`,
      recommendation:
        "Crop tightly around the handwriting line(s) while leaving a clean margin around all strokes.",
    });
  }

  return {
    width: originalWidth,
    height: originalHeight,
    blurScore,
    glareRatio,
    borderInkRatio,
    inkCoverage,
    warnings,
  };
}

/**
 * Computes lightweight client-side image quality heuristics for single-image
 * signature uploads matching backend compute_signature_quality_warnings.
 */
export async function analyzeSignatureImageQuality(
  previewUrl: string,
  originalWidth: number,
  originalHeight: number
): Promise<ImageQualityReport> {
  const img = await loadImageElement(previewUrl);

  const maxSide = 360;
  const scale = Math.min(1, maxSide / Math.max(originalWidth, originalHeight));
  const w = Math.max(24, Math.round(originalWidth * scale));
  const h = Math.max(24, Math.round(originalHeight * scale));

  const canvas = document.createElement("canvas");
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  if (!ctx) {
    throw new Error("Browser 2D canvas unavailable for signature quality pre-check.");
  }
  ctx.drawImage(img, 0, 0, w, h);
  const { data } = ctx.getImageData(0, 0, w, h);

  const totalPixels = w * h;
  const gray = new Float32Array(totalPixels);
  let glarePixels = 0;
  let darkInkPixels = 0;
  let shadePixels = 0;
  const paperValues: number[] = [];

  for (let i = 0; i < totalPixels; i++) {
    const idx = i * 4;
    const r = data[idx];
    const g = data[idx + 1];
    const b = data[idx + 2];
    const lum = 0.299 * r + 0.587 * g + 0.114 * b;
    gray[i] = lum;
    const spread = Math.max(r, g, b) - Math.min(r, g, b);
    if (lum >= 248 && spread <= 6) glarePixels++;
    if (lum < 170) {
      darkInkPixels++;
    } else {
      paperValues.push(lum);
      if (lum >= 140 && lum < 225) shadePixels++;
    }
  }

  let lapSum = 0;
  let lapSqSum = 0;
  let lapCount = 0;
  for (let y = 1; y < h - 1; y++) {
    for (let x = 1; x < w - 1; x++) {
      const idx = y * w + x;
      const lap =
        gray[idx - 1] + gray[idx + 1] + gray[idx - w] + gray[idx + w] - 4 * gray[idx];
      lapSum += lap;
      lapSqSum += lap * lap;
      lapCount++;
    }
  }
  const lapMean = lapCount > 0 ? lapSum / lapCount : 0;
  const blurScore =
    lapCount > 0 ? Math.max(0, lapSqSum / lapCount - lapMean * lapMean) : 0;

  const marginX = Math.max(2, Math.round(w * 0.04));
  const marginY = Math.max(2, Math.round(h * 0.04));
  let borderPixels = 0;
  let borderInk = 0;
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const onBorder =
        x < marginX || x >= w - marginX || y < marginY || y >= h - marginY;
      if (!onBorder) continue;
      borderPixels++;
      if (gray[y * w + x] < 165) borderInk++;
    }
  }

  const glareRatio = glarePixels / totalPixels;
  const inkCoverage = darkInkPixels / totalPixels;
  const borderInkRatio = borderPixels > 0 ? borderInk / borderPixels : 0;
  const paperShadeRatio = shadePixels / totalPixels;
  let paperSpread = 0;
  if (paperValues.length > 0) {
    paperValues.sort((a, b) => a - b);
    const p10 = paperValues[Math.floor(paperValues.length * 0.1)];
    const p90 =
      paperValues[Math.min(paperValues.length - 1, Math.floor(paperValues.length * 0.9))];
    paperSpread = p90 - p10;
  }

  const warnings: QualityWarning[] = [];
  if (originalWidth < 160 || originalHeight < 64) {
    warnings.push({
      code: "low_resolution",
      label: "Low Resolution",
      severity: "warning",
      detail: `Signature image is ${originalWidth}×${originalHeight} px; fine stroke edges may be lost below ~160×64 px.`,
      recommendation: "Upload a clearer signature crop at 160×64 px or larger.",
    });
  }
  if (blurScore < 120) {
    warnings.push({
      code: "blur",
      label: "Possible Focus / Motion Blur",
      severity: "warning",
      detail: `Edge sharpness score is low (${blurScore.toFixed(0)}). Soft strokes can affect single-image screening.`,
      recommendation: "Capture an in-focus photo or clean scan before analyzing.",
    });
  }
  if (
    glareRatio > 0.1 &&
    glareRatio < 0.85 &&
    inkCoverage < 0.25 &&
    paperShadeRatio >= 0.12 &&
    paperSpread >= 28
  ) {
    warnings.push({
      code: "glare",
      label: "Uneven Lighting / Glare Risk",
      severity: "caution",
      detail: `${(glareRatio * 100).toFixed(0)}% highlights alongside shaded regions (paper spread ${paperSpread.toFixed(0)}).`,
      recommendation: "Use even indirect lighting without flash hotspots or heavy shadows.",
    });
  }
  if (borderInkRatio > 0.08 || inkCoverage < 0.005 || inkCoverage > 0.45) {
    warnings.push({
      code: "poor_crop",
      label: "Poor Crop / Framing",
      severity: "caution",
      detail:
        "Signature ink covers <0.5% or >45% of the frame, or touches outer borders.",
      recommendation: "Crop cleanly around the signature with a small white margin.",
    });
  }

  return {
    width: originalWidth,
    height: originalHeight,
    blurScore,
    glareRatio,
    borderInkRatio,
    inkCoverage,
    warnings,
  };
}
