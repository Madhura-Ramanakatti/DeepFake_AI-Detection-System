export type DemoSampleKind =
  | "handwriting_clean"
  | "handwriting_degraded"
  | "signature_ref_1"
  | "signature_ref_2"
  | "signature_query"
  | "signature_degraded";

function drawStrokePath(
  ctx: CanvasRenderingContext2D,
  points: Array<[number, number]>,
  strokeStyle: string,
  lineWidth: number
) {
  if (points.length < 2) return;
  ctx.strokeStyle = strokeStyle;
  ctx.lineWidth = lineWidth;
  ctx.lineCap = "round";
  ctx.lineJoin = "round";
  ctx.beginPath();
  ctx.moveTo(points[0][0], points[0][1]);
  for (let i = 1; i < points.length - 1; i++) {
    const midX = (points[i][0] + points[i + 1][0]) / 2;
    const midY = (points[i][1] + points[i + 1][1]) / 2;
    ctx.quadraticCurveTo(points[i][0], points[i][1], midX, midY);
  }
  const last = points[points.length - 1];
  ctx.lineTo(last[0], last[1]);
  ctx.stroke();
}

export async function createDemoImageFile(
  kind: DemoSampleKind
): Promise<File> {
  const canvas = document.createElement("canvas");
  const ctx = canvas.getContext("2d");
  if (!ctx) {
    throw new Error("Canvas context unavailable to build demo image.");
  }

  if (kind === "handwriting_clean") {
    canvas.width = 760;
    canvas.height = 180;
    ctx.fillStyle = "#F4F3EE";
    ctx.fillRect(0, 0, canvas.width, canvas.height);

    // Subtle paper grain
    for (let i = 0; i < 1600; i++) {
      ctx.fillStyle = i % 2 === 0 ? "rgba(0,0,0,0.03)" : "rgba(255,255,255,0.04)";
      ctx.fillRect((i * 73) % canvas.width, (i * 41) % canvas.height, 2, 2);
    }

    ctx.fillStyle = "#1E293B";
    ctx.font = "italic 44px Georgia, serif";
    ctx.fillText("Sample handwritten line for demo check", 42, 104);
  } else if (kind === "handwriting_degraded") {
    // Low resolution + glare + clipped border to trigger client quality warnings
    canvas.width = 220;
    canvas.height = 56;
    const grad = ctx.createLinearGradient(0, 0, 220, 56);
    grad.addColorStop(0, "#CBD5E1");
    grad.addColorStop(0.55, "#FFFFFF");
    grad.addColorStop(1, "#FFFFFF");
    ctx.fillStyle = grad;
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    ctx.filter = "blur(1.4px)";
    ctx.fillStyle = "#475569";
    ctx.font = "italic 24px Georgia, serif";
    ctx.fillText("Clipped blurry text", -6, 18);
    ctx.filter = "none";
  } else if (kind === "signature_degraded") {
    canvas.width = 140;
    canvas.height = 56;
    const grad = ctx.createLinearGradient(0, 0, 140, 56);
    grad.addColorStop(0, "#CBD5E1");
    grad.addColorStop(0.6, "#FFFFFF");
    grad.addColorStop(1, "#FFFFFF");
    ctx.fillStyle = grad;
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    ctx.filter = "blur(1.4px)";
    drawStrokePath(
      ctx,
      [
        [-4, 42],
        [24, 10],
        [54, 46],
        [86, 14],
        [124, 40],
        [146, 18],
      ],
      "#475569",
      2.4
    );
    ctx.filter = "none";
  } else {
    canvas.width = 480;
    canvas.height = 180;
    ctx.fillStyle = "#F8FAFC";
    ctx.fillRect(0, 0, canvas.width, canvas.height);

    const offset = kind === "signature_ref_2" ? 8 : kind === "signature_query" ? -4 : 0;
    drawStrokePath(
      ctx,
      [
        [48, 128 + offset],
        [72, 46],
        [105, 134],
        [134, 78 + offset],
        [168, 114],
        [208, 66],
        [242, 122 - offset],
        [288, 92],
        [338, 108],
        [416, 84 + offset],
      ],
      "#0F172A",
      3.5
    );
    drawStrokePath(
      ctx,
      [
        [64, 144],
        [210, 136 + offset],
        [390, 128],
      ],
      "#1E293B",
      2.2
    );
  }

  const blob = await new Promise<Blob>((resolve, reject) => {
    canvas.toBlob(
      (b) => (b ? resolve(b) : reject(new Error("Failed to encode demo PNG."))),
      "image/png"
    );
  });

  const fileNames: Record<DemoSampleKind, string> = {
    handwriting_clean: "demo_handwriting_clean.png",
    handwriting_degraded: "demo_handwriting_low_quality.png",
    signature_ref_1: "demo_reference_sig_01.png",
    signature_ref_2: "demo_reference_sig_02.png",
    signature_query: "demo_query_sig.png",
    signature_degraded: "demo_signature_low_quality.png",
  };

  return new File([blob], fileNames[kind], { type: "image/png" });
}
