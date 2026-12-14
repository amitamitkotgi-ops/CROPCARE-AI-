"""
CROPCARE AI - Plant-Level Longitudinal Progression Monitoring & Capture Comparability
Module: app.ml.progression

Provides:
- Capture condition comparability assessment (illumination, blur disparity, leaf geometry)
- Mathematical zero-variance and negative correlation guards with strict [0.0, 1.0] clamping
- Plant-level longitudinal progression trajectory evaluation
- Handling of Healthy <-> Diseased transitions without null arithmetic
- Scientifically cautious terminology for visual foliage observations
"""

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image

from app.core.config import settings

logger = logging.getLogger(__name__)


@dataclass
class ProgressionConfig:
    """Configurable parameters and provisional prototype thresholds for progression analysis."""
    provisional_disclaimer: str = (
        "Provisional prototype thresholds for longitudinal research. "
        "Requires agronomic calibration per cultivar."
    )
    min_capture_reliability: float = 0.50
    min_laplacian_variance: float = 80.0
    max_blur_disparity: float = 0.60
    min_lab_hist_correlation: float = 0.65
    max_geometry_disparity: float = 0.40
    weights: Dict[str, float] = field(
        default_factory=lambda: {"lighting": 0.40, "blur": 0.30, "geometry": 0.30}
    )
    trajectory_deadband_percent: float = 3.0
    min_elapsed_hours: float = 0.0

    @classmethod
    def from_json(cls, config_path: Path) -> "ProgressionConfig":
        """Loads progression configuration from a JSON file, with fallback defaults."""
        if not config_path.exists():
            logger.warning("[ProgressionConfig] Missing %s, using defaults.", config_path)
            return cls()

        try:
            with open(config_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            return cls(
                provisional_disclaimer=data.get(
                    "provisional_disclaimer",
                    cls.provisional_disclaimer
                ),
                min_capture_reliability=float(data.get("min_capture_reliability", 0.50)),
                min_laplacian_variance=float(data.get("min_laplacian_variance", 80.0)),
                max_blur_disparity=float(data.get("max_blur_disparity", 0.60)),
                min_lab_hist_correlation=float(data.get("min_lab_hist_correlation", 0.65)),
                max_geometry_disparity=float(data.get("max_geometry_disparity", 0.40)),
                weights=data.get(
                    "weights",
                    {"lighting": 0.40, "blur": 0.30, "geometry": 0.30}
                ),
                trajectory_deadband_percent=float(data.get("trajectory_deadband_percent", 3.0)),
                min_elapsed_hours=float(data.get("min_elapsed_hours", 0.0)),
            )
        except Exception as e:
            logger.error("[ProgressionConfig] Failed to parse %s: %s", config_path, e)
            return cls()


def compute_laplacian_variance(image_rgb: np.ndarray) -> float:
    """
    Computes the focus measure using the variance of the Laplacian:
    sigma^2 = Var(nabla^2 I_gray).
    """
    if image_rgb is None or image_rgb.size == 0:
        return 0.0
    try:
        gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
        lap = cv2.Laplacian(gray, cv2.CV_64F)
        var = float(lap.var())
        return max(0.0, var)
    except Exception as e:
        logger.warning("[Progression] Laplacian variance computation failed: %s", e)
        return 0.0


def compute_lab_histogram(
    image_rgb: np.ndarray,
    mask: Optional[Any] = None,
    bins: int = 32
) -> np.ndarray:
    """
    Computes a normalized 32-bin histogram of the L* (Lightness) channel in CIE LAB color space.
    If a leaf mask is provided, restricts computation to segmented leaf pixels.
    """
    if image_rgb is None or image_rgb.size == 0:
        return np.zeros((bins, 1), dtype=np.float32)

    try:
        if isinstance(mask, tuple):
            mask = mask[0]

        lab = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2LAB)
        l_channel = lab[:, :, 0]

        cv_mask = None
        if mask is not None and hasattr(mask, "size") and mask.size == image_rgb.shape[:2]:
            cv_mask = (mask > 0).astype(np.uint8) * 255
            if cv2.countNonZero(cv_mask) == 0:
                cv_mask = None  # Fall back to whole image if mask is completely empty

        hist = cv2.calcHist([l_channel], [0], cv_mask, [bins], [0, 256])
        cv2.normalize(hist, hist, alpha=0, beta=1, norm_type=cv2.NORM_MINMAX)
        return hist.astype(np.float32)
    except Exception as e:
        logger.warning("[Progression] LAB histogram calculation failed: %s", e)
        return np.zeros((bins, 1), dtype=np.float32)


def compute_histogram_correlation(
    hist1: np.ndarray,
    hist2: np.ndarray
) -> Tuple[float, List[str]]:
    """
    Calculates histogram correlation between two normalized histograms.
    Guards against zero-variance and negative correlations:
    - Zero variance: returns 0.0 with warning.
    - Negative correlation: clamped to 0.0 (indicates opposing illumination profiles).
    - Returns normalized score in [0.0, 1.0].
    """
    warnings: List[str] = []
    if hist1 is None or hist2 is None or hist1.size == 0 or hist2.size == 0:
        return 0.0, ["Missing or unreadable color histogram vector."]

    try:
        var1 = float(np.var(hist1))
        var2 = float(np.var(hist2))

        # Zero-variance guard
        if var1 < 1e-9 or var2 < 1e-9:
            warnings.append(
                "Zero-variance luminance histogram detected (overexposed, underexposed, or uniform frame)."
            )
            return 0.0, warnings

        raw_corr = float(cv2.compareHist(hist1, hist2, cv2.HISTCMP_CORREL))

        if raw_corr < 0.0:
            warnings.append(
                f"Negative histogram correlation ({raw_corr:.3f}) detected; opposing tone profiles."
            )

        # Strictly clamp to [0.0, 1.0]
        clamped_score = max(0.0, min(1.0, raw_corr))
        return clamped_score, warnings
    except Exception as e:
        logger.warning("[Progression] compareHist failed: %s", e)
        return 0.0, [f"Histogram correlation failed: {str(e)}"]


def compute_leaf_geometry(mask: Optional[Any]) -> Tuple[float, float, bool]:
    """
    Calculates leaf contour geometry descriptors:
    1. Aspect Ratio: Width / Height of bounding rectangle.
    2. Circularity / Isoperimetric ratio: Q = (Perimeter)^2 / (4*pi*Area).

    Returns:
        (aspect_ratio, isoperimetric_ratio, is_valid)
    """
    if mask is None:
        return 0.0, 0.0, False

    if isinstance(mask, tuple):
        mask = mask[0]

    if not hasattr(mask, "size") or mask.size == 0:
        return 0.0, 0.0, False

    try:
        bin_mask = (mask > 0).astype(np.uint8)
        area = int(np.sum(bin_mask))
        if area < 100:
            return 0.0, 0.0, False

        contours, _ = cv2.findContours(bin_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return 0.0, 0.0, False

        largest = max(contours, key=cv2.contourArea)
        x, y, w, h = cv2.boundingRect(largest)
        aspect_ratio = float(w) / float(max(1, h))

        perimeter = float(cv2.arcLength(largest, closed=True))
        c_area = float(cv2.contourArea(largest))
        if c_area > 0:
            circularity = (perimeter ** 2) / (4.0 * np.pi * c_area)
        else:
            circularity = 0.0

        return aspect_ratio, circularity, True
    except Exception as e:
        logger.warning("[Progression] Geometry calculation failed: %s", e)
        return 0.0, 0.0, False


def evaluate_capture_comparability(
    image1_rgb: Optional[np.ndarray],
    image2_rgb: Optional[np.ndarray],
    mask1: Optional[np.ndarray] = None,
    mask2: Optional[np.ndarray] = None,
    sigma1: Optional[float] = None,
    sigma2: Optional[float] = None,
    config: Optional[ProgressionConfig] = None,
) -> Tuple[float, bool, List[str], Dict[str, float]]:
    """
    Evaluates capture comparability between baseline (1) and current (2) observations.
    All components are clamped to [0.0, 1.0].

    Returns:
        (composite_score, is_comparable, warnings_list, component_scores_dict)
    """
    cfg = config or ProgressionConfig()
    warnings: List[str] = []

    # 1. Missing Image Check
    if image1_rgb is None or image2_rgb is None:
        warnings.append("Reference leaf image file unavailable on disk for comparison.")
        return 0.0, False, warnings, {"lighting": 0.0, "blur": 0.0, "geometry": 0.0}

    # 2. Lighting / CIE LAB Component
    hist1 = compute_lab_histogram(image1_rgb, mask=mask1)
    hist2 = compute_lab_histogram(image2_rgb, mask=mask2)
    s_light, light_warns = compute_histogram_correlation(hist1, hist2)
    warnings.extend(light_warns)

    if s_light < cfg.min_lab_hist_correlation and not light_warns:
        warnings.append(
            f"Significant illumination shift detected (Correlation {s_light:.2f} < {cfg.min_lab_hist_correlation:.2f})."
        )

    # 3. Sharpness / Blur Component
    s1 = sigma1 if sigma1 is not None else compute_laplacian_variance(image1_rgb)
    s2 = sigma2 if sigma2 is not None else compute_laplacian_variance(image2_rgb)

    if s1 < cfg.min_laplacian_variance or s2 < cfg.min_laplacian_variance:
        warnings.append(
            f"Excessive focus blur detected (Baseline: {s1:.1f}, Current: {s2:.1f}; Minimum: {cfg.min_laplacian_variance:.1f})."
        )

    max_sigma = max(s1, s2)
    if max_sigma > 0:
        delta_blur = abs(s1 - s2) / max_sigma
    else:
        delta_blur = 1.0

    delta_blur_clamped = max(0.0, min(1.0, float(delta_blur)))
    s_blur = max(0.0, min(1.0, 1.0 - delta_blur_clamped))

    if delta_blur_clamped > cfg.max_blur_disparity:
        warnings.append(
            f"Substantial focus blur disparity between observations ({delta_blur_clamped * 100:.1f}%)."
        )

    # 4. Geometry / Framing Component
    ar1, q1, ok1 = compute_leaf_geometry(mask1)
    ar2, q2, ok2 = compute_leaf_geometry(mask2)

    if ok1 and ok2:
        max_ar = max(ar1, ar2)
        delta_ar = abs(ar1 - ar2) / max_ar if max_ar > 0 else 0.0

        max_q = max(q1, q2)
        delta_q = abs(q1 - q2) / max_q if max_q > 0 else 0.0

        delta_geom = 0.5 * min(1.0, delta_ar) + 0.5 * min(1.0, delta_q)
        delta_geom_clamped = max(0.0, min(1.0, float(delta_geom)))
        s_geom = max(0.0, min(1.0, 1.0 - delta_geom_clamped))

        if delta_geom_clamped > cfg.max_geometry_disparity:
            warnings.append(
                f"Perspective or leaf contour disparity exceeds threshold ({delta_geom_clamped * 100:.1f}%)."
            )
    else:
        # Fall back gracefully when mask geometry is unavailable
        s_geom = 0.50
        warnings.append("Leaf boundary geometry unavailable in one or both observations.")

    # 5. Composite Score & Clamping
    w_l = cfg.weights.get("lighting", 0.40)
    w_b = cfg.weights.get("blur", 0.30)
    w_g = cfg.weights.get("geometry", 0.30)
    w_sum = w_l + w_b + w_g
    if w_sum <= 0:
        w_sum = 1.0

    raw_composite = (w_l * s_light + w_b * s_blur + w_g * s_geom) / w_sum
    c_prov = max(0.0, min(1.0, float(raw_composite)))

    is_comparable = bool(c_prov >= cfg.min_capture_reliability)
    if not is_comparable:
        warnings.append(
            f"Provisional capture-comparability score ({c_prov:.2f}) below threshold ({cfg.min_capture_reliability:.2f})."
        )

    component_scores = {
        "lighting": round(float(s_light), 4),
        "blur": round(float(s_blur), 4),
        "geometry": round(float(s_geom), 4),
    }

    return round(c_prov, 4), is_comparable, warnings, component_scores


def evaluate_progression_trajectory(
    baseline_condition: str,
    baseline_severity: Optional[float],
    current_condition: str,
    current_severity: Optional[float],
    elapsed_days: float,
    comparability_score: float,
    is_comparable: bool,
    warnings: List[str],
    config: Optional[ProgressionConfig] = None,
) -> Dict[str, Any]:
    """
    Computes progression trajectory and rate across two observations of the same plant.
    Enforces safe arithmetic for Healthy observations (where severity_percentage is None).
    Uses scientifically cautious terminology.
    """
    cfg = config or ProgressionConfig()
    deadband = cfg.trajectory_deadband_percent

    # 1. Non-Comparable Gate
    if not is_comparable:
        return {
            "progression_status": "Indeterminate",
            "delta_severity_percentage": None,
            "daily_progression_rate": None,
            "elapsed_days": round(max(0.0, elapsed_days), 2),
            "capture_reliability_score": comparability_score,
            "is_comparable": False,
            "condition_warnings": warnings,
            "specimen_scope": "plant_level",
            "disclaimer": cfg.provisional_disclaimer,
            "observation_summary": (
                "Photographic capture comparability is insufficient for objective progression analysis. "
                "Observations differ significantly in lighting, sharpness, or perspective angle."
            ),
        }

    # 2. Map Effective Severity for Progression Arithmetic
    # (Without mutating the original record contracts)
    s_base_eff = 0.0 if baseline_condition == "Healthy" else (baseline_severity or 0.0)
    s_curr_eff = 0.0 if current_condition == "Healthy" else (current_severity or 0.0)

    delta_s = round(s_curr_eff - s_base_eff, 2)
    dt = max(0.0, elapsed_days)
    daily_rate = round(delta_s / dt, 4) if dt > 0.0 else 0.0

    # 3. Determine Trajectory State using Scientifically Cautious Terminology
    if baseline_condition == "Healthy" and current_condition == "Healthy":
        status = "Healthy Condition Maintained"
        summary = "No visible foliar lesions detected in either baseline or follow-up observation."
    elif baseline_condition == "Healthy" and current_condition == "Diseased":
        status = "New Visible Lesions Detected"
        summary = (
            f"Foliar lesions emerged since previous healthy observation; "
            f"estimated damage area is {s_curr_eff:.1f}%."
        )
    elif baseline_condition == "Diseased" and current_condition == "Healthy":
        status = "No visible foliar lesions detected in this observation"
        summary = (
            f"Current observation exhibits symptom-free foliage "
            f"(baseline observed damage was {s_base_eff:.1f}%)."
        )
    else:
        # Both Diseased
        if delta_s < -deadband:
            status = "Estimated reduction in visible lesion surface area"
            summary = (
                f"Visible lesion area decreased by {abs(delta_s):.1f}% "
                f"(exceeds provisional prototype threshold of {deadband:.1f}%)."
            )
        elif delta_s > deadband:
            status = "Estimated expansion in visible lesion surface area"
            summary = (
                f"Visible lesion area increased by {delta_s:.1f}% "
                f"(exceeds provisional prototype threshold of {deadband:.1f}%)."
            )
        else:
            status = "Stable within provisional noise deadband"
            summary = (
                f"Visible lesion area change ({delta_s:+.1f}%) is within "
                f"the provisional measurement deadband (±{deadband:.1f}%)."
            )

    return {
        "progression_status": status,
        "delta_severity_percentage": delta_s,
        "daily_progression_rate": daily_rate,
        "elapsed_days": round(dt, 2),
        "capture_reliability_score": comparability_score,
        "is_comparable": True,
        "condition_warnings": warnings,
        "specimen_scope": "plant_level",
        "disclaimer": cfg.provisional_disclaimer,
        "observation_summary": summary,
    }


def save_standardized_leaf_image(
    image_rgb: np.ndarray,
    output_path: Path,
    max_dim: int = 800
) -> str:
    """
    Saves a standardized leaf photograph preserving sufficient detail (up to 800x800)
    for multi-temporal blur and histogram comparisons, independent of the 224x224 classifier tensor.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pil_img = Image.fromarray(image_rgb)

    w, h = pil_img.size
    if max(w, h) > max_dim:
        pil_img.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)

    pil_img.save(str(output_path), format="JPEG", quality=92, optimize=True)
    return str(output_path)
