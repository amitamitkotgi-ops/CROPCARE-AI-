"""
CROPCARE AI - Disease Severity Estimation Test Suite
Module: tests.test_severity

Comprehensive test suite verifying:
1. Synthetic geometric fixtures with mathematically verified lesion areas.
2. Strict isolation and decoupling of Healthy plant condition from severity tiers.
3. Mandatory spatial containment invariant: M_lesion ⊆ M_leaf.
4. Robust quality gates for zero-leaf, low-coverage, and invalid images.
5. Dynamic threshold configurability via SeverityConfig.
6. Diagnostic overlay rendering without in-place mutation.
7. Integration smoke test on validation partition images (data/processed/val/).
"""

import sys
import os
import unittest
from pathlib import Path
from typing import Tuple, List, Dict, Any, Optional
from PIL import Image

# Ensure project root is in sys.path
project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

import numpy as np
import cv2

from app.ml.severity import (
    SeverityConfig,
    extract_leaf_mask,
    extract_lesion_mask,
    calculate_disease_severity,
    create_severity_overlay
)


class TestSeverityEstimation(unittest.TestCase):
    """Unit and integration test cases for foliar disease severity engine."""

    @classmethod
    def setUpClass(cls):
        cls.val_dir = project_root / "data" / "processed" / "val"
        cls.config = SeverityConfig()

    def _create_synthetic_leaf(
        self,
        img_size: int = 256,
        leaf_radius: int = 80,
        lesion_ratio: float = 0.0
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int, int]:
        """
        Synthesizes a controlled botanical test fixture:
        - Neutral off-white/light gray background [230, 230, 230]
        - Emerald green circular leaf [35, 145, 45] (in RGB)
        - Concentric or circular necrotic brown lesion [115, 65, 30]
        Returns:
            - synthetic_image_rgb
            - ground_truth_leaf_mask
            - ground_truth_lesion_mask
            - expected_leaf_area_px
            - expected_lesion_area_px
        """
        img = np.full((img_size, img_size, 3), 230, dtype=np.uint8)  # Background
        center = (img_size // 2, img_size // 2)

        # Draw green leaf disk
        gt_leaf = np.zeros((img_size, img_size), dtype=np.uint8)
        cv2.circle(gt_leaf, center, leaf_radius, 255, thickness=-1)
        leaf_pixels = np.where(gt_leaf > 0)
        img[leaf_pixels] = [35, 145, 45]  # Green foliar tissue

        expected_leaf_area = int(np.sum(gt_leaf > 0))

        # Draw necrotic lesion if ratio > 0
        gt_lesion = np.zeros((img_size, img_size), dtype=np.uint8)
        if lesion_ratio > 0.0:
            # Area proportional to leaf_radius^2 * lesion_ratio
            lesion_radius = int(leaf_radius * np.sqrt(lesion_ratio))
            cv2.circle(gt_lesion, center, lesion_radius, 255, thickness=-1)
            # Ensure strictly within leaf
            gt_lesion = cv2.bitwise_and(gt_lesion, gt_leaf)
            lesion_pixels = np.where(gt_lesion > 0)
            img[lesion_pixels] = [115, 65, 30]  # Necrotic brown tissue

        expected_lesion_area = int(np.sum(gt_lesion > 0))

        return img, gt_leaf, gt_lesion, expected_leaf_area, expected_lesion_area

    def test_01_synthetic_geometric_ratios_exact_math(self):
        """Verifies severity calculation on mathematically known geometric leaf and lesion fixtures."""
        test_ratios = [0.05, 0.20, 0.45]

        for target_ratio in test_ratios:
            img, gt_leaf, gt_lesion, exp_leaf_px, exp_lesion_px = self._create_synthetic_leaf(
                img_size=256,
                leaf_radius=85,
                lesion_ratio=target_ratio
            )
            theoretical_percent = (exp_lesion_px / exp_leaf_px) * 100.0

            result = calculate_disease_severity(
                image_rgb=img,
                predicted_class="tomato_early_blight",
                config=self.config
            )

            self.assertEqual(result["condition"], "Diseased")
            self.assertEqual(result["quality_status"], "PASSED")
            self.assertIsNotNone(result["affected_area_percentage"])

            # Verify calculated percentage is within close tolerance of theoretical geometric ground truth
            calc_percent = result["affected_area_percentage"]
            self.assertAlmostEqual(
                calc_percent,
                theoretical_percent,
                delta=3.5,
                msg=f"Discrepancy in synthetic ratio calculation for target {target_ratio*100}%"
            )

            # Check expected tier mapping
            if theoretical_percent < self.config.low_max_percent:
                self.assertEqual(result["severity_tier"], "Low")
            elif theoretical_percent <= self.config.medium_max_percent:
                self.assertEqual(result["severity_tier"], "Medium")
            else:
                self.assertEqual(result["severity_tier"], "High")

    def test_02_healthy_condition_bypass_decoupling(self):
        """Mandatory Safeguard: Healthy plants must return condition 'Healthy' and severity None (N/A)."""
        img, _, _, _, _ = self._create_synthetic_leaf(img_size=256, leaf_radius=80, lesion_ratio=0.0)

        # Test with diverse naming variations
        for healthy_label in ["tomato_healthy", "Tomato___healthy", "Healthy"]:
            result = calculate_disease_severity(
                image_rgb=img,
                predicted_class=healthy_label,
                config=self.config
            )

            self.assertEqual(result["condition"], "Healthy")
            self.assertIsNone(
                result["severity_tier"],
                "Healthy plants must NEVER be assigned a severity tier (e.g. Low or 0%)."
            )
            self.assertEqual(result["affected_area_percentage"], 0.0)
            self.assertEqual(result["quality_status"], "HEALTHY_NON_DISEASED")

    def test_03_strict_lesion_enclosure_invariant(self):
        """Mandatory Safeguard: M_lesion must strictly be a subset of M_leaf (zero pixels outside leaf)."""
        img, _, _, _, _ = self._create_synthetic_leaf(img_size=256, leaf_radius=80, lesion_ratio=0.25)

        leaf_mask, _ = extract_leaf_mask(img, self.config)
        lesion_mask, _ = extract_lesion_mask(img, leaf_mask, self.config)

        # Invariant check: Any pixel in lesion_mask must also be positive in leaf_mask
        outside_pixels = np.sum((lesion_mask > 0) & (leaf_mask == 0))
        self.assertEqual(
            outside_pixels, 0,
            f"Lesion mask breached leaf containment! {outside_pixels} lesion pixels found outside leaf."
        )
        self.assertTrue(np.all(lesion_mask <= leaf_mask))

    def test_04_zero_division_and_invalid_image_safeguards(self):
        """Verifies behavior on degenerate inputs (empty, dark, or non-leaf images)."""
        # Case A: Solid black image (0 leaf area)
        black_img = np.zeros((256, 256, 3), dtype=np.uint8)
        res_black = calculate_disease_severity(black_img, "tomato_late_blight", self.config)
        self.assertIsNone(res_black["severity_tier"])
        self.assertIn("UNRELIABLE_SEGMENTATION", res_black["quality_status"])

        # Case B: Tiny green speck (< 500 px minimum leaf area threshold)
        speck_img = np.full((256, 256, 3), 200, dtype=np.uint8)
        cv2.circle(speck_img, (128, 128), 5, [35, 145, 45], thickness=-1)  # ~78 px area
        res_speck = calculate_disease_severity(speck_img, "tomato_late_blight", self.config)
        self.assertIsNone(res_speck["severity_tier"])
        self.assertIn("LEAF_TOO_SMALL", res_speck["quality_status"])

        # Case C: Solid white image (no foliage)
        white_img = np.full((256, 256, 3), 255, dtype=np.uint8)
        res_white = calculate_disease_severity(white_img, "tomato_bacterial_spot", self.config)
        self.assertIsNone(res_white["severity_tier"])
        self.assertIn("UNRELIABLE_SEGMENTATION", res_white["quality_status"])

    def test_05_threshold_configurability_without_code_changes(self):
        """Verifies that changing SeverityConfig thresholds dynamically alters tier assignments."""
        # Create a synthetic sample with ~8% lesion ratio
        img, _, _, _, _ = self._create_synthetic_leaf(img_size=256, leaf_radius=80, lesion_ratio=0.08)

        # Standard config: low_max = 10% -> 8% falls in "Low"
        cfg_standard = SeverityConfig(low_max_percent=10.0, medium_max_percent=30.0)
        res1 = calculate_disease_severity(img, "tomato_early_blight", cfg_standard)
        self.assertEqual(res1["severity_tier"], "Low")

        # Custom stricter config: low_max = 5% -> 8% must now fall in "Medium"
        cfg_strict = SeverityConfig(low_max_percent=5.0, medium_max_percent=20.0)
        res2 = calculate_disease_severity(img, "tomato_early_blight", cfg_strict)
        self.assertEqual(res2["severity_tier"], "Medium")

    def test_06_overlay_rendering_and_immutability(self):
        """Verifies overlay generation preserves original image and dimensions."""
        orig_h, orig_w = 280, 340
        dummy_img = np.random.randint(0, 256, (orig_h, orig_w, 3), dtype=np.uint8)
        img_copy = dummy_img.copy()

        leaf_mask = np.zeros((orig_h, orig_w), dtype=np.uint8)
        cv2.circle(leaf_mask, (170, 140), 90, 255, -1)

        lesion_mask = np.zeros((orig_h, orig_w), dtype=np.uint8)
        cv2.circle(lesion_mask, (170, 140), 30, 255, -1)

        overlay = create_severity_overlay(dummy_img, leaf_mask, lesion_mask)

        # 1. Output dimensions match original image exactly
        self.assertEqual(overlay.shape, (orig_h, orig_w, 3))
        self.assertEqual(overlay.dtype, np.uint8)

        # 2. Input image is not modified in-place
        self.assertTrue(np.array_equal(dummy_img, img_copy))

    def test_07_validation_image_smoke_test(self):
        """Integration smoke test: executes severity engine on actual validation images."""
        if not self.val_dir.exists():
            self.skipTest(f"Validation directory not found at {self.val_dir}")

        diseased_classes = [
            "tomato_bacterial_spot",
            "tomato_early_blight",
            "tomato_late_blight",
            "tomato_septoria_leaf_spot"
        ]

        for cname in diseased_classes:
            cdir = self.val_dir / cname
            imgs = list(cdir.glob("*.JPG")) + list(cdir.glob("*.jpg"))
            if not imgs:
                continue

            sample_path = imgs[0]
            pil_img = Image.open(sample_path).convert("RGB")
            img_arr = np.array(pil_img)

            res = calculate_disease_severity(img_arr, cname, self.config)

            self.assertEqual(res["condition"], "Diseased")
            self.assertEqual(res["predicted_class"], cname)
            self.assertIn(res["severity_tier"], ["Low", "Medium", "High", None])
            self.assertIn("leaf_mask", res)
            self.assertIn("lesion_mask", res)

            # Ensure containment invariant holds on real images
            self.assertTrue(np.all(res["lesion_mask"] <= res["leaf_mask"]))


if __name__ == "__main__":
    unittest.main()

