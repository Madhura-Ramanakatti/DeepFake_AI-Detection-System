"""Inference runtime for Handwriting (ConvNeXt-Tiny) and Signature (Siamese CNN)."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .architectures import (
    SiameseSignatureCNN,
    build_convnext_handwriting,
    build_convnext_single_signature,
)
from .preprocessing import (
    HANDWRITING_CANVAS_H,
    HANDWRITING_CANVAS_W,
    SIGNATURE_CANVAS_SIZE,
    SIGNATURE_MODEL_SIZE,
    compute_handwriting_quality_warnings,
    compute_signature_quality_warnings,
    extract_handwriting_tile_arrays,
    handwriting_normalized_to_tensor_array,
    normalize_handwriting_image,
    normalize_signature_image,
    signature_normalized_to_tensor_array,
    single_signature_normalized_to_tensor_array,
)

from .signature_v2_runtime import (
    load_signature_v2_model,
    normalize_signature_otsu_v2,
    safe_resolve_signature_to_l,
    signature_v2_canvas_to_tensor,
)

ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_CKPT_DIR = ROOT / "models" / "checkpoints"
DEFAULT_SIG_V2_CKPT = (
    ROOT / "models" / "experiments" / "signature_v2" / "best_signature_v2.pt"
)


class ModelNotReadyError(RuntimeError):
    """Raised when a required trained model checkpoint is missing or unloadable."""


class ModelRegistry:
    def __init__(
        self,
        ckpt_dir: Path = DEFAULT_CKPT_DIR,
        single_sig_ckpt_path: Path | None = None,
    ) -> None:
        self.ckpt_dir = ckpt_dir
        self.single_sig_ckpt_path = (
            single_sig_ckpt_path
            if single_sig_ckpt_path is not None
            else (
                DEFAULT_SIG_V2_CKPT
                if ckpt_dir == DEFAULT_CKPT_DIR
                else ckpt_dir / "best_signature_v2.pt"
            )
        )
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.hw_model: torch.nn.Module | None = None
        self.hw_meta: dict = {}
        self.hw_error: str | None = None

        self.sig_model: SiameseSignatureCNN | None = None
        self.sig_meta: dict = {}
        self.sig_error: str | None = None

        self.single_sig_model: torch.nn.Module | None = None
        self.single_sig_meta: dict = {}
        self.single_sig_error: str | None = None

    def load_models(self) -> None:
        self._load_handwriting_model()
        self._load_signature_model()
        self._load_single_signature_model()

    def _load_handwriting_model(self) -> None:
        ckpt_path = self.ckpt_dir / "convnext_handwriting.pt"
        if not ckpt_path.exists():
            self.hw_model = None
            self.hw_error = f"Handwriting checkpoint not found at {ckpt_path}."
            return
        try:
            saved = torch.load(ckpt_path, map_location=self.device, weights_only=True)
            model = build_convnext_handwriting(num_classes=2, use_imagenet_init=False)
            model.load_state_dict(saved["state_dict"])
            model.to(self.device).eval()
            self.hw_model = model
            self.hw_meta = {
                "model_name": saved.get("model_name", "ConvNeXt-Tiny-Handwriting"),
                "model_version": saved.get("model_version", "unknown"),
                "temperature": float(saved.get("temperature", 1.0)),
                "canvas_h": int(saved.get("canvas_h", HANDWRITING_CANVAS_H)),
                "canvas_w": int(saved.get("canvas_w", HANDWRITING_CANVAS_W)),
            }
            self.hw_error = None
        except Exception as exc:
            self.hw_model = None
            self.hw_error = f"Failed to load handwriting checkpoint: {exc}"

    def _load_signature_model(self) -> None:
        ckpt_path = self.ckpt_dir / "siamese_signature.pt"
        if not ckpt_path.exists():
            self.sig_model = None
            self.sig_error = f"Signature checkpoint not found at {ckpt_path}."
            return
        try:
            saved = torch.load(ckpt_path, map_location=self.device, weights_only=True)
            emb_dim = int(saved.get("embedding_dim", 128))
            model = SiameseSignatureCNN(embedding_dim=emb_dim)
            model.load_state_dict(saved["state_dict"])
            model.to(self.device).eval()
            self.sig_model = model
            self.sig_meta = {
                "model_name": saved.get("model_name", "SiameseCNN-Contrastive"),
                "model_version": saved.get("model_version", "unknown"),
                "tau_genuine": float(saved.get("tau_genuine", 0.55)),
                "tau_eer": float(saved.get("tau_eer", 0.70)),
                "tau_forgery": float(saved.get("tau_forgery", 0.85)),
            }
            self.sig_error = None
        except Exception as exc:
            self.sig_model = None
            self.sig_error = f"Failed to load signature checkpoint: {exc}"

    def _load_single_signature_model(self) -> None:
        ckpt_path = self.single_sig_ckpt_path
        if not ckpt_path.exists():
            self.single_sig_model = None
            self.single_sig_error = (
                f"Single-image signature v2 checkpoint not found at {ckpt_path}."
            )
            return
        try:
            model, meta = load_signature_v2_model(ckpt_path, self.device)
            self.single_sig_model = model
            self.single_sig_meta = meta
            self.single_sig_error = None
        except Exception as exc:
            self.single_sig_model = None
            self.single_sig_error = (
                f"Failed to load single-image signature v2 checkpoint: {exc}"
            )

    @torch.no_grad()
    def predict_handwriting(self, raw_img: Image.Image) -> dict:
        if self.hw_model is None:
            raise ModelNotReadyError(
                self.hw_error or "Handwriting model is not loaded."
            )

        warnings = compute_handwriting_quality_warnings(raw_img)
        norm_img = normalize_handwriting_image(
            raw_img, target_height=self.hw_meta["canvas_h"]
        )
        tiles = extract_handwriting_tile_arrays(
            norm_img,
            target_h=self.hw_meta["canvas_h"],
            target_w=self.hw_meta["canvas_w"],
            max_tiles=6,
        )
        x = torch.from_numpy(np.stack(tiles, axis=0)).to(self.device)
        logits = self.hw_model(x).mean(dim=0, keepdim=True)
        temp = max(0.2, self.hw_meta["temperature"])
        probs = torch.softmax(logits / temp, dim=1)[0].cpu().numpy()

        p_human = float(probs[0])
        p_synth = float(probs[1])
        # Normalized predictive entropy + quality penalty as uncertainty proxy
        eps = 1e-7
        entropy = -(
            p_human * math.log(max(eps, p_human)) + p_synth * math.log(max(eps, p_synth))
        ) / math.log(2.0)
        uncertainty_margin = min(0.35, round(0.05 + 0.15 * entropy + 0.04 * len(warnings), 3))

        if abs(p_synth - 0.5) < 0.12 or (len(warnings) >= 2 and abs(p_synth - 0.5) < 0.22):
            classification = "uncertain"
            headline = "Uncertain / Borderline Estimate"
            conf_label = "Low"
        elif p_human > p_synth:
            classification = "human_written"
            headline = "Leans Human-Written Estimate"
            conf_label = "Moderate" if warnings or p_human < 0.80 else "Elevated"
        else:
            classification = "synthetic_ai"
            headline = "Leans Synthetic / AI-Generated Estimate"
            conf_label = "Moderate" if warnings or p_synth < 0.80 else "Elevated"

        notes = [
            f"Calibrated logits (temperature={temp:.3f}) across {len(tiles)} native-scale {self.hw_meta['canvas_h']}x{self.hw_meta['canvas_w']} tile(s).",
            (
                f"{len(warnings)} image quality warning(s) detected; reliability may be reduced."
                if warnings
                else "No major orientation, blur, glare, low-resolution, or crop warnings detected."
            ),
        ]

        return {
            "is_mock": False,
            "model_name": self.hw_meta["model_name"],
            "model_version": self.hw_meta["model_version"],
            "classification": classification,
            "headline": headline,
            "human_probability": round(p_human, 4),
            "synthetic_probability": round(p_synth, 4),
            "uncertainty_margin": uncertainty_margin,
            "confidence_label": conf_label,
            "quality_warnings": warnings,
            "notes": notes,
            "limitations": [
                "Statistical estimate trained on IAM-line (human) and English OpenHand-Synth (Graves-RNN synthetic) lines.",
                "Accuracy can degrade substantially on unseen AI generators (e.g., diffusion/GAN), camera photos of screens, or heavy compression.",
                "Not forensic or legal proof of authorship.",
            ],
            "disclaimer": "RESEARCH ESTIMATE ONLY: Probabilistic model output, not proof of human authorship or AI generation.",
        }

    @torch.no_grad()
    def compare_signatures(
        self, reference_items: list[tuple[str, Image.Image]], query_img: Image.Image
    ) -> dict:
        if self.sig_model is None:
            raise ModelNotReadyError(
                self.sig_error or "Signature comparison model is not loaded."
            )
        if not reference_items:
            raise ValueError("At least 1 genuine reference signature is required.")

        q_norm = normalize_signature_image(query_img, target_size=SIGNATURE_CANVAS_SIZE)
        q_arr = signature_normalized_to_tensor_array(q_norm, target_size=SIGNATURE_MODEL_SIZE)
        q_tensor = torch.from_numpy(q_arr).unsqueeze(0).to(self.device)
        q_emb = self.sig_model.forward_one(q_tensor)

        ref_scores = []
        distances = []
        for idx, (ref_name, ref_img) in enumerate(reference_items, start=1):
            r_norm = normalize_signature_image(ref_img, target_size=SIGNATURE_CANVAS_SIZE)
            r_arr = signature_normalized_to_tensor_array(r_norm, target_size=SIGNATURE_MODEL_SIZE)
            r_tensor = torch.from_numpy(r_arr).unsqueeze(0).to(self.device)
            r_emb = self.sig_model.forward_one(r_tensor)
            dist = float(torch.nn.functional.pairwise_distance(r_emb, q_emb, p=2).item())
            sim = float(np.exp(-dist))
            distances.append(dist)
            ref_scores.append(
                {
                    "reference_index": idx,
                    "reference_name": ref_name,
                    "similarity_score": round(sim, 4),
                    "distance_score": round(dist, 4),
                }
            )

        mean_dist = float(np.mean(distances))
        mean_sim = float(np.exp(-mean_dist))
        tau_g = self.sig_meta["tau_genuine"]
        tau_f = self.sig_meta["tau_forgery"]

        if mean_dist < tau_g:
            outcome = "likely_genuine"
            headline = "Likely Genuine"
            explanation = (
                f"Mean embedding distance ({mean_dist:.3f}) is below the calibrated genuine threshold ({tau_g:.3f}) "
                f"across {len(reference_items)} reference signature(s)."
            )
        elif mean_dist >= tau_f:
            outcome = "possible_forgery"
            headline = "Possible Forgery"
            explanation = (
                f"Mean embedding distance ({mean_dist:.3f}) exceeds the calibrated forgery threshold ({tau_f:.3f}) "
                f"relative to the supplied reference signature(s)."
            )
        else:
            outcome = "inconclusive"
            headline = "Inconclusive"
            explanation = (
                f"Mean embedding distance ({mean_dist:.3f}) falls inside the uncertain margin "
                f"[{tau_g:.3f}, {tau_f:.3f}). Provide cleaner or additional genuine references or perform manual review."
            )

        spread = float(np.std(distances)) if len(distances) > 1 else 0.0
        uncertainty_band = (
            f"Single reference only (higher uncertainty; distance={mean_dist:.3f})"
            if len(reference_items) == 1
            else f"±{max(0.05, spread):.3f} embedding distance std across {len(reference_items)} references"
        )

        return {
            "is_mock": False,
            "model_name": self.sig_meta["model_name"],
            "model_version": self.sig_meta["model_version"],
            "outcome": outcome,
            "headline": headline,
            "reference_count": len(reference_items),
            "mean_similarity": round(mean_sim, 4),
            "mean_distance": round(mean_dist, 4),
            "uncertainty_band": uncertainty_band,
            "reference_scores": ref_scores,
            "explanation": explanation,
            "limitations": [
                "Offline static image comparison lacks pen pressure, stroke speed, and writing-order dynamics.",
                "Natural intra-signer variation (rushed signing, pen type, scan quality) or skilled visual imitations can cause errors.",
                "Trained on Western/Latin offline benchmarks (CEDAR/T0KII and SigDetectVerifyFlow); non-Latin scripts are out of domain.",
            ],
            "legal_disclaimer": (
                "NOT LEGAL AUTHENTICATION: Signature comparison provides an experimental similarity estimate against supplied references "
                "and is not proof of identity or legal authenticity."
            ),
        }

    @torch.no_grad()
    def predict_single_signature(self, raw_img: Image.Image) -> dict:
        if self.single_sig_model is None:
            raise ModelNotReadyError(
                self.single_sig_error
                or "Single-image signature model is not loaded."
            )

        warnings = compute_signature_quality_warnings(
            safe_resolve_signature_to_l(raw_img)
        )
        canvas_size = self.single_sig_meta["canvas_size"]
        norm_img = normalize_signature_otsu_v2(raw_img, target_size=canvas_size)
        arr = signature_v2_canvas_to_tensor(norm_img, target_size=canvas_size)
        x = torch.from_numpy(arr).unsqueeze(0).to(self.device)
        logits = self.single_sig_model(x)
        temp = max(0.2, self.single_sig_meta["temperature"])
        probs = torch.softmax(logits / temp, dim=1)[0].cpu().numpy()

        genuine_score = float(probs[0])
        forged_score = float(probs[1])
        tau_eer = float(self.single_sig_meta["cal_tau_eer"])
        margin = float(self.single_sig_meta["inconclusive_band"])
        low_t = max(0.05, tau_eer - margin)
        high_t = min(0.95, tau_eer + margin)

        eps = 1e-7
        entropy = -(
            genuine_score * math.log(max(eps, genuine_score))
            + forged_score * math.log(max(eps, forged_score))
        ) / math.log(2.0)
        uncertainty_margin = min(
            0.35, round(0.07 + 0.14 * entropy + 0.04 * len(warnings), 3)
        )

        # Abstain on borderline scores or quality-compromised inputs near threshold
        severe_quality = any(w["code"] == "poor_crop" for w in warnings) and len(warnings) >= 2
        if (
            severe_quality
            or (len(warnings) >= 2 and abs(forged_score - tau_eer) < 0.20)
            or (low_t <= forged_score < high_t)
        ):
            outcome = "inconclusive"
            headline = "Inconclusive"
            conf_label = "Low"
        elif forged_score < low_t:
            outcome = "genuine_like"
            headline = "Genuine-like"
            conf_label = (
                "Moderate" if warnings or forged_score >= 0.30 else "Elevated"
            )
        else:
            outcome = "forgery_like"
            headline = "Forgery-like"
            conf_label = (
                "Moderate" if warnings or forged_score < 0.85 else "Elevated"
            )

        notes = [
            (
                f"Temperature-scaled scores (T={temp:.4f}, fitted on held-out 6-signer calibration split) on "
                f"palette-safe {canvas_size[0]}x{canvas_size[1]} Otsu canvas; EER threshold={tau_eer:.4f} "
                f"(Inconclusive band [{low_t:.4f}, {high_t:.4f}))."
            ),
            (
                "Calibrated on clean CEDAR scans only (sealed test ECE=0.0737, Brier=0.1760; "
                "6-signer calibration LOOCV ECE=0.1096). Treat percentages as experimental CEDAR-calibrated estimates, not universal probabilities."
            ),
            (
                f"{len(warnings)} image quality warning(s) detected; reliability may be reduced."
                if warnings
                else "No major resolution, blur, glare, or framing warnings detected."
            ),
        ]

        return {
            "is_mock": False,
            "model_name": self.single_sig_meta["model_name"],
            "model_version": self.single_sig_meta["model_version"],
            "outcome": outcome,
            "headline": headline,
            "genuine_score": round(genuine_score, 4),
            "forged_score": round(forged_score, 4),
            "scores_are_calibrated": True,
            "score_type": "calibrated_probabilities",
            "calibration_ece_test": 0.0737,
            "calibration_brier_test": 0.1760,
            "operating_threshold": round(tau_eer, 4),
            "uncertainty_margin": uncertainty_margin,
            "confidence_label": conf_label,
            "quality_warnings": warnings,
            "notes": notes,
            "limitations": [
                "Trained only on offline English/Western CEDAR signatures (T0KII/signatures-dataset); evaluates static stroke cues without a signer reference.",
                "'Forged' refers to human skilled forgeries only—this model does NOT detect AI-generated signatures.",
                "Sealed 12-signer test accuracy is 74.83% at EER threshold (78.90% resolved accuracy excluding 21.01% Inconclusive; ROC-AUC 0.8226), with per-signer accuracy spanning 47.9% to 91.7%.",
                "Camera/phone backgrounds, shadows, or non-Western scripts fall outside the CEDAR scan domain.",
            ],
            "legal_disclaimer": (
                "EXPERIMENTAL SCREENING ONLY — NOT LEGAL AUTHENTICATION: This score does not prove signer identity, forgery, AI generation, or legal signature authenticity."
            ),
        }
