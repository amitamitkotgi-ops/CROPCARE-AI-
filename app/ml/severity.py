"""
CROPCARE AI - Disease Severity Estimation Engine
Module: app.ml.severity

Estimates visible disease-affected foliar area relative to visible leaf area.
Follows rigorous agricultural computer vision guidelines:
1. Strict separation of Healthy plant condition from disease severity tiers.
2. Two-stage classical computer vision: leaf boundary segmentation followed by intraleaf lesion segmentation.
3. Invariant containment: lesion mask is strictly a subset of the leaf mask (M_lesion ⊆ M_leaf).
4. Configurable provisional prototype thresholds with explicit validation disclaimers.
5. Robust quality-gate checks that flag unreliable or invalid segmentations.
"""

import os
import sys
import json
from pathlib import Path
from dataclasses import dataclass, asdict
from typing import Dict, Any, Tuple, Optional, Union

# Ensure project root is in sys.path
project_root = Path(__file__).resolve().parent.parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

import numpy as np
import cv2
from PIL import Image

# Set non-interactive matplotlib backend
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent / "severity_config.json"


@dataclass
class SeverityConfig:
    """Configurable parameters and provisional thresholds for severity estimation."""
    low_max_percent: float = 10.0
    medium_max_percent: float = 30.0
    min_leaf_area_px: int = 500
    min_leaf_coverage_ratio: float = 0.05
    max_leaf_coverage_ratio: float = 0.98
    min_solidity: float = 0.25
    hsv_hue_min: int = 25
    hsv_hue_max: int = 95
    hsv_sat_min: int = 25
    hsv_val_min: int = 25
    exg_min_threshold: float = 5.0
    is_provisional: bool = True
    disclaimer: str = (
        "Provisional prototype thresholds based on visible damaged foliar surface; "
        "subject to agronomic calibration per pathogen."
    )

    @classmethod
    def from_json(cls, config_path: Union[str, Path] = DEFAULT_CONFIG_PATH) -> "SeverityConfig":
        """Loads configuration from JSON file with graceful fallback to defaults."""
        config_path = Path(config_path)
        if not config_path.exists():
            return cls()

        with open(config_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        thresh = data.get("thresholds", {})
        qc = data.get("quality_checks", {})
        ct = data.get("color_thresholds", {})
        hsv = ct.get("hsv_leaf", {})

        return cls(
            low_max_percent=float(thresh.get("low_max_percent", 10.0)),
            medium_max_percent=float(thresh.get("medium_max_percent", 30.0)),
            min_leaf_area_px=int(qc.get("min_leaf_area_px", 500)),
            min_leaf_coverage_ratio=float(qc.get("min_leaf_coverage_ratio", 0.05)),
            max_leaf_coverage_ratio=float(qc.get("max_leaf_coverage_ratio", 0.98)),
            min_solidity=float(qc.get("min_solidity", 0.25)),
            hsv_hue_min=int(hsv.get("hue_min", 25)),
            hsv_hue_max=int(hsv.get("hue_max", 95)),
            hsv_sat_min=int(hsv.get("sat_min", 25)),
            hsv_val_min=int(hsv.get("val_min", 25)),
            exg_min_threshold=float(ct.get("exg_min_threshold", 5.0)),
            is_provisional=bool(data.get("is_provisional", True)),
            disclaimer=str(data.get("disclaimer", cls.disclaimer))
        )


def extract_leaf_mask(
    image_rgb: np.ndarray,
    config: Optional[SeverityConfig] = None
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Extracts the binary leaf mask (M_leaf) from an RGB image using HSV chrominance,
    Excess Green Index (ExG), and contour consolidation.

    Args:
        image_rgb: RGB uint8 array of shape (H, W, 3).
        config: SeverityConfig instance.

    Returns:
        Tuple of:
            - leaf_mask: Binary uint8 array of shape (H, W) where 255 = leaf, 0 = background.
            - quality_metrics: Dictionary of geometry and coverage metrics for quality gating.
    """
    if config is None:
        config = SeverityConfig()

    if image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
        raise ValueError(f"image_rgb must be shape (H, W, 3), got {image_rgb.shape}")

    h, w = image_rgb.shape[:2]
    total_img_pixels = h * w

    # 1. HSV foliage color space segmentation
    hsv = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2HSV)
    lower_hsv = np.array([config.hsv_hue_min, config.hsv_sat_min, config.hsv_val_min], dtype=np.uint8)
    upper_hsv = np.array([config.hsv_hue_max, 255, 255], dtype=np.uint8)
    mask_hsv = cv2.inRange(hsv, lower_hsv, upper_hsv)

    # 2. Excess Green Index (ExG = 2G - R - B)
    # Plant phenotyping index highlighting photosynthetically active chlorophyll
    r = image_rgb[:, :, 0].astype(np.float32)
    g = image_rgb[:, :, 1].astype(np.float32)
    b = image_rgb[:, :, 2].astype(np.float32)
    exg = 2.0 * g - r - b
    mask_exg = np.uint8((exg > config.exg_min_threshold) * 255)

    # Combined chromatic foliage mask
    initial_mask = cv2.bitwise_or(mask_hsv, mask_exg)

    # 3. Morphological closing to seal internal venation and puncture voids
    kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    closed_mask = cv2.morphologyEx(initial_mask, cv2.MORPH_CLOSE, kernel_close, iterations=2)

    # 4. Contour extraction to isolate the leaf body and exclude background noise
    contours, _ = cv2.findContours(closed_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    leaf_mask = np.zeros((h, w), dtype=np.uint8)
    leaf_area_px = 0
    solidity = 0.0

    if contours:
        # Sort contours by area in descending order
        valid_contours = [c for c in contours if cv2.contourArea(c) >= 100]
        if valid_contours:
            # Primary leaf body (largest contiguous contour) + significant leaflet fragments
            main_contour = max(valid_contours, key=cv2.contourArea)
            main_area = cv2.contourArea(main_contour)
            hull = cv2.convexHull(main_contour)
            hull_area = cv2.contourArea(hull)
            solidity = float(main_area / hull_area) if hull_area > 0 else 0.0

            # Include main contour and significant secondary leaflet contours (> 5% of main)
            selected_contours = [c for c in valid_contours if cv2.contourArea(c) >= 0.05 * main_area]
            cv2.drawContours(leaf_mask, selected_contours, -1, 255, thickness=cv2.FILLED)

            # Fill interior holes inside the selected contours
            kernel_fill = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
            leaf_mask = cv2.morphologyEx(leaf_mask, cv2.MORPH_CLOSE, kernel_fill, iterations=1)
            leaf_area_px = int(np.sum(leaf_mask > 0))

    coverage_ratio = float(leaf_area_px / total_img_pixels) if total_img_pixels > 0 else 0.0

    # 5. Quality gate evaluation
    is_valid = True
    qc_reason = "PASSED"

    if leaf_area_px < config.min_leaf_area_px:
        is_valid = False
        qc_reason = f"LEAF_TOO_SMALL (area={leaf_area_px}px < min={config.min_leaf_area_px}px)"
    elif coverage_ratio < config.min_leaf_coverage_ratio:
        is_valid = False
        qc_reason = f"LOW_COVERAGE (ratio={coverage_ratio:.3f} < min={config.min_leaf_coverage_ratio:.3f})"
    elif coverage_ratio > config.max_leaf_coverage_ratio:
        is_valid = False
        qc_reason = f"SUSPECT_BACKGROUND (ratio={coverage_ratio:.3f} > max={config.max_leaf_coverage_ratio:.3f})"
    elif solidity < config.min_solidity:
        is_valid = False
        qc_reason = f"LOW_SOLIDITY (solidity={solidity:.3f} < min={config.min_solidity:.3f})"

    quality_metrics = {
        "leaf_area_px": leaf_area_px,
        "total_img_pixels": total_img_pixels,
        "coverage_ratio": round(coverage_ratio, 4),
        "solidity": round(solidity, 4),
        "is_valid": is_valid,
        "qc_reason": qc_reason
    }

    return leaf_mask, quality_metrics


def extract_lesion_mask(
    image_rgb: np.ndarray,
    leaf_mask: np.ndarray,
    config: Optional[SeverityConfig] = None
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Extracts candidate disease lesions strictly within the leaf boundary using
    CIE LAB color deviation from healthy foliar tissue.

    Enforces mandatory invariant: M_lesion ⊆ M_leaf.

    Args:
        image_rgb: RGB uint8 array of shape (H, W, 3).
        leaf_mask: Binary uint8 array of shape (H, W).
        config: SeverityConfig instance.

    Returns:
        Tuple of:
            - lesion_mask: Binary uint8 array of shape (H, W) where 255 = lesion, 0 = healthy/bg.
            - lesion_metrics: Dictionary containing candidate lesion metrics.
    """
    if config is None:
        config = SeverityConfig()

    h, w = image_rgb.shape[:2]
    lesion_mask = np.zeros((h, w), dtype=np.uint8)

    leaf_pixels_idx = np.where(leaf_mask > 0)
    leaf_area_px = int(len(leaf_pixels_idx[0]))

    if leaf_area_px == 0:
        return lesion_mask, {"lesion_area_px": 0, "status": "EMPTY_LEAF_MASK"}

    # Convert to CIE LAB color space
    lab = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2LAB)
    l_chan = lab[:, :, 0]  # Luminance (0 to 255 in OpenCV)
    a_chan = lab[:, :, 1]  # Green (<128) to Red (>128)
    b_chan = lab[:, :, 2]  # Blue (<128) to Yellow (>128)

    # Extract pixel distributions strictly within the leaf boundary
    l_leaf = l_chan[leaf_pixels_idx].astype(np.float32)
    a_leaf = a_chan[leaf_pixels_idx].astype(np.float32)
    b_leaf = b_chan[leaf_pixels_idx].astype(np.float32)

    # Statistical baseline for healthy leaf tissue
    # Healthy tomato foliage is characterized by low a* (green) and moderate L*
    a_median = float(np.median(a_leaf))
    b_median = float(np.median(b_leaf))
    l_median = float(np.median(l_leaf))
    l_low_thresh = float(np.percentile(l_leaf, 35.0))

    # 1. Necrotic Lesion Detection:
    # Characterized by loss of green (a* shifts toward red/brown) and luminance depression
    necrotic_condition = (
        (a_chan.astype(np.float32) > a_median + 8.0) |
        ((l_chan.astype(np.float32) < l_low_thresh) & (a_chan.astype(np.float32) > a_median + 3.0))
    )

    # 2. Chlorotic Halo Detection (Yellowing margins around fungal/bacterial spots):
    # Elevated b* (yellowing) with moderate luminance
    chlorotic_condition = (
        (b_chan.astype(np.float32) > b_median + 16.0) &
        (a_chan.astype(np.float32) > a_median + 2.0) &
        (l_chan.astype(np.float32) > 60)
    )

    candidate_lesions = (necrotic_condition | chlorotic_condition) & (leaf_mask > 0)
    raw_lesion_mask = np.uint8(candidate_lesions * 255)

    # 3. Morphological filtering:
    # Remove isolated 1-pixel sensor noise and consolidate lesion bodies
    kernel_open = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    cleaned_lesions = cv2.morphologyEx(raw_lesion_mask, cv2.MORPH_OPEN, kernel_open)

    kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    consolidated_lesions = cv2.morphologyEx(cleaned_lesions, cv2.MORPH_CLOSE, kernel_close)

    # 4. MANDATORY INVARIANT: Strict spatial enclosure (M_lesion ⊆ M_leaf)
    lesion_mask = cv2.bitwise_and(consolidated_lesions, leaf_mask)

    # Cryptographic invariant check
    assert np.all(lesion_mask <= leaf_mask), "CRITICAL: Lesion mask breached leaf boundary constraint!"

    lesion_area_px = int(np.sum(lesion_mask > 0))

    lesion_metrics = {
        "lesion_area_px": lesion_area_px,
        "a_median": round(a_median, 2),
        "b_median": round(b_median, 2),
        "l_median": round(l_median, 2),
        "status": "PASSED"
    }

    return lesion_mask, lesion_metrics


def calculate_disease_severity(
    image_rgb: np.ndarray,
    predicted_class: str,
    config: Optional[SeverityConfig] = None
) -> Dict[str, Any]:
    """
    Executes end-to-end disease severity estimation on an RGB leaf image.

    Args:
        image_rgb: RGB uint8 image array (H, W, 3).
        predicted_class: Model classification label (e.g. 'tomato_early_blight' or 'tomato_healthy').
        config: SeverityConfig instance.

    Returns:
        Structured diagnosis dictionary containing:
            - 'condition': 'Healthy' or 'Diseased'
            - 'severity_tier': 'Low', 'Medium', 'High', or None (for Healthy / Invalid)
            - 'affected_area_percentage': float percentage in [0.0, 100.0]
            - 'leaf_area_px': integer pixel count
            - 'lesion_area_px': integer pixel count
            - 'quality_status': 'PASSED', 'HEALTHY_NON_DISEASED', or specific failure code
            - 'is_provisional_threshold': bool (always True for prototype)
            - 'disclaimer': Explicit validation caveat
    """
    if config is None:
        config = SeverityConfig()

    norm_class = predicted_class.lower().strip()

    # ------------------ SAFEGUARD 1: HEALTHY CONDITION DECOUPLING ------------------
    # Healthy leaves have zero disease by definition; severity tiers are undefined/null
    if "healthy" in norm_class:
        # Still compute leaf boundary to verify a valid leaf exists
        leaf_mask, qc = extract_leaf_mask(image_rgb, config)
        return {
            "condition": "Healthy",
            "predicted_class": predicted_class,
            "severity_tier": None,
            "affected_area_percentage": 0.0,
            "leaf_area_px": qc["leaf_area_px"],
            "lesion_area_px": 0,
            "quality_status": "HEALTHY_NON_DISEASED",
            "is_provisional_threshold": config.is_provisional,
            "disclaimer": "Healthy is a distinct plant condition; foliar severity estimation is not applicable.",
            "leaf_mask": leaf_mask,
            "lesion_mask": np.zeros_like(leaf_mask)
        }

    # ------------------ STAGE 1: LEAF BOUNDARY SEGMENTATION ------------------
    leaf_mask, qc = extract_leaf_mask(image_rgb, config)

    # ------------------ SAFEGUARD 2: QUALITY GATE CHECK ------------------
    if not qc["is_valid"]:
        return {
            "condition": "Diseased",
            "predicted_class": predicted_class,
            "severity_tier": None,
            "affected_area_percentage": None,
            "leaf_area_px": qc["leaf_area_px"],
            "lesion_area_px": None,
            "quality_status": f"UNRELIABLE_SEGMENTATION: {qc['qc_reason']}",
            "is_provisional_threshold": config.is_provisional,
            "disclaimer": "Leaf segmentation quality gate failed; numerical severity cannot be reported reliably.",
            "leaf_mask": leaf_mask,
            "lesion_mask": np.zeros_like(leaf_mask)
        }

    # ------------------ STAGE 2: INTRALEAF LESION SEGMENTATION ------------------
    lesion_mask, lm = extract_lesion_mask(image_rgb, leaf_mask, config)

    leaf_area_px = qc["leaf_area_px"]
    lesion_area_px = lm["lesion_area_px"]

    # ------------------ SAFEGUARD 3: DIVISION BY ZERO GUARD ------------------
    if leaf_area_px <= 0:
        return {
            "condition": "Diseased",
            "predicted_class": predicted_class,
            "severity_tier": None,
            "affected_area_percentage": None,
            "leaf_area_px": 0,
            "lesion_area_px": 0,
            "quality_status": "FAILED_ZERO_LEAF_AREA",
            "is_provisional_threshold": config.is_provisional,
            "disclaimer": "No leaf tissue detected in image.",
            "leaf_mask": leaf_mask,
            "lesion_mask": lesion_mask
        }

    # ------------------ STAGE 3: RATIO & PROVISIONAL TIER MAPPING ------------------
    affected_percent = (lesion_area_px / leaf_area_px) * 100.0
    affected_percent = round(float(np.clip(affected_percent, 0.0, 100.0)), 2)

    if affected_percent < config.low_max_percent:
        tier = "Low"
    elif affected_percent <= config.medium_max_percent:
        tier = "Medium"
    else:
        tier = "High"

    return {
        "condition": "Diseased",
        "predicted_class": predicted_class,
        "severity_tier": tier,
        "affected_area_percentage": affected_percent,
        "leaf_area_px": leaf_area_px,
        "lesion_area_px": lesion_area_px,
        "quality_status": "PASSED",
        "is_provisional_threshold": config.is_provisional,
        "disclaimer": config.disclaimer,
        "leaf_mask": leaf_mask,
        "lesion_mask": lesion_mask
    }


def create_severity_overlay(
    image_rgb: np.ndarray,
    leaf_mask: np.ndarray,
    lesion_mask: np.ndarray,
    alpha: float = 0.5
) -> np.ndarray:
    """
    Renders an agronomic diagnostic overlay on the original RGB leaf:
    - Outlines the leaf perimeter in bright emerald green.
    - Highlights segmented necrotic/chlorotic lesions in amber/red.

    Args:
        image_rgb: Original RGB uint8 array (H, W, 3).
        leaf_mask: Binary uint8 leaf boundary mask (H, W).
        lesion_mask: Binary uint8 lesion candidate mask (H, W).
        alpha: Blending transparency for lesion highlights.

    Returns:
        np.ndarray: Blended RGB diagnostic image (H, W, 3) preserving original resolution.
    """
    overlay = image_rgb.copy()

    # 1. Highlight segmented lesions in vibrant amber/red [255, 60, 20]
    lesion_indices = np.where(lesion_mask > 0)
    if len(lesion_indices[0]) > 0:
        colored_lesions = np.zeros_like(image_rgb)
        colored_lesions[lesion_indices] = [255, 50, 20]  # Amber-red
        # Alpha blend over original pixels
        overlay[lesion_indices] = (
            (1.0 - alpha) * image_rgb[lesion_indices] + alpha * colored_lesions[lesion_indices]
        ).astype(np.uint8)

    # 2. Draw leaf contour boundary in bright green [0, 255, 70]
    contours, _ = cv2.findContours(leaf_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(overlay, contours, -1, (0, 255, 70), thickness=2)

    return overlay


def save_severity_analysis_figure(
    image_rgb: np.ndarray,
    diagnosis: Dict[str, Any],
    output_path: Union[str, Path]
) -> None:
    """
    Renders and exports a 4-panel diagnostic figure for validation inspection:
    [1. Original Leaf | 2. Leaf Boundary Mask | 3. Lesion Mask | 4. Diagnostic Overlay]
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    leaf_mask = diagnosis.get("leaf_mask", np.zeros(image_rgb.shape[:2], dtype=np.uint8))
    lesion_mask = diagnosis.get("lesion_mask", np.zeros(image_rgb.shape[:2], dtype=np.uint8))
    overlay = create_severity_overlay(image_rgb, leaf_mask, lesion_mask)

    fig, axes = plt.subplots(1, 4, figsize=(18, 5))

    # Panel 1: Original Image
    axes[0].imshow(image_rgb)
    axes[0].set_title(f"1. Original Leaf ({image_rgb.shape[1]}x{image_rgb.shape[0]})", fontsize=10, fontweight="bold")
    axes[0].axis("off")

    # Panel 2: Leaf Mask
    axes[1].imshow(leaf_mask, cmap="gray")
    leaf_px = diagnosis.get("leaf_area_px") or 0
    axes[1].set_title(f"2. Leaf Mask (M_leaf)\n{leaf_px:,} pixels", fontsize=10, fontweight="bold")
    axes[1].axis("off")

    # Panel 3: Lesion Mask
    axes[2].imshow(lesion_mask, cmap="hot")
    lesion_px = diagnosis.get("lesion_area_px") or 0
    axes[2].set_title(f"3. Lesion Mask (M_lesion)\n{lesion_px:,} pixels", fontsize=10, fontweight="bold")
    axes[2].axis("off")

    # Panel 4: Diagnostic Overlay
    axes[3].imshow(overlay)
    condition = diagnosis.get("condition", "Unknown")
    tier = diagnosis.get("severity_tier", "N/A")
    ratio = diagnosis.get("affected_area_percentage", "N/A")
    qc = diagnosis.get("quality_status", "UNKNOWN")

    if condition == "Healthy":
        badge_text = "Condition: HEALTHY\nSeverity: N/A"
    else:
        badge_text = f"Tier: {tier} (Ratio: {ratio}%)\nQC: {qc}"

    axes[3].set_title(f"4. Diagnostic Overlay\n{badge_text}", fontsize=10, fontweight="bold")
    axes[3].axis("off")

    pred_class = diagnosis.get("predicted_class", "Sample")
    fig.suptitle(
        f"CROPCARE AI Disease Severity Analysis — {pred_class}\n"
        "[PROVISIONAL PROTOTYPE ESTIMATE: Visible foliar damage ratio, not clinical biopsy]",
        fontsize=12,
        fontweight="bold",
        y=1.03
    )

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

