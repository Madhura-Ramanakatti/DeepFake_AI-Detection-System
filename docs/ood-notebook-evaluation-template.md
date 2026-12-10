# Real-World Notebook & Phone-Photo OOD Evaluation Template

> **Purpose:** Track out-of-distribution (OOD) camera and notebook captures separately from the held-out Phase 7 `IAM-line` / `OpenHand-Synth` primary split (`docs/phase7-evaluation-report.md`). Never alter raw model scores, tune thresholds on test samples, or merge OOD captures into the Phase 7 headline accuracy.

---

## 1. Scoring & Counting Rules

For each ground-truth human or synthetic real-world sample evaluated against `ConvNeXt-Tiny-Handwriting`:

1. **Binary Evaluation (`p_synthetic >= 0.50`):**
   - Ground truth `human` with `p_synthetic >= 0.50` -> **False Positive (FP)** (increases OOD FPR).
   - Ground truth `synthetic` with `p_synthetic < 0.50` -> **False Negative (FN)** (increases OOD FNR).
2. **Tri-State / Abstention Evaluation (`human_written` | `synthetic_ai` | `uncertain`):**
   - Record whether the app returned `uncertain` (`|p_synthetic - 0.5| < 0.12` or `len(warnings) >= 2 and |p_synthetic - 0.5| < 0.22`).
   - Report **Selective Coverage** (`non_uncertain / total`) alongside **Accuracy on Non-Abstained Calls**, rather than hiding abstentions or counting them as correct.
3. **Orientation / Capture Paired Logging:**
   - When re-testing a sideways or multi-line photo after user rotation or single-line cropping, log **both** the raw original upload row and the user-adjusted row as distinct capture conditions (`raw_original` vs. `rotated_horizontal` / `single_line_crop`) rather than overwriting the original failure.

---

## 2. Sample Log Table

| Sample ID | Ground Truth | Capture Condition | Dimensions (`W×H`) | Ruled Paper | Multi-Line | Warnings Triggered | `p_human` | `p_synthetic` | Binary Outcome (`0.50`) | UI Classification | Notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `ood-hw-001-raw` | `human` | `raw_original` (`rotated_90_ccw`, phone JPEG `21.8 KB`) | `156×1119` | `yes` (ruled + margin) | `yes` (~2–3 lines) | `2` (`low_resolution` verified; 2nd pre-patch warning off-screen; post-patch also flags `wrong_orientation`) | `0.326` | `0.673` | **FP** | `uncertain` (`±27%`, Low) | Vertical portrait strip compressed to `~18×128` on `128×384` canvas; keep raw result unmodified. |
| `ood-hw-001-rot` | `human` | `rotated_horizontal` (user `Rotate 90°` PNG) | `1119×156` | `yes` | `yes` | *(fill after test)* | *(TBD)* | *(TBD)* | *(TBD)* | *(TBD)* | Paired check isolating 90° rotation effect from ruled-line / multi-line domain shift. |

---

## 3. Aggregate Reporting Checklist

Before claiming any improvement on real notebook photos:

- Collect paired captures across multiple writers (`>= 10` distinct human writers, horizontal vs. rotated, plain vs. ruled paper, single-line vs. multi-line crops) and any available synthetic captures.
- Report raw binary accuracy, **FPR**, **FNR**, **tri-state coverage**, **non-abstained accuracy**, and **ECE / score shift** per capture condition.
- Keep `normalize_handwriting_image` unchanged unless a dedicated retraining + re-evaluation phase is explicitly approved.
