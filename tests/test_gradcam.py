"""
CROPCARE AI - Grad-CAM Visual Explainability Test Suite
Module: tests.test_gradcam

Tests Grad-CAM implementation against strict criteria:
1. Auto-identifies correct final convolutional layer (model.features[-1]).
2. Generates valid 2D heatmaps with finite values in [0.0, 1.0].
3. Preserves original image dimensions and immutability (no in-place mutation).
4. Handles CPU and CUDA device placement seamlessly.
5. Guarantees zero modification to model weights.
6. Integrates with real validation images and exports visualizations.
"""

import sys
import os
import unittest
from pathlib import Path

# Ensure project root is in sys.path
project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

from app.ml.model import build_mobilenet_v3_small, load_checkpoint
from app.ml.gradcam import (
    GradCAM,
    overlay_heatmap,
    explain_image,
    save_gradcam_visualization
)


class TestGradCAM(unittest.TestCase):
    """Unit and integration test cases for Grad-CAM explainability engine."""

    @classmethod
    def setUpClass(cls):
        cls.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        cls.model_path = project_root / "models" / "best_model.pth"
        cls.val_dir = project_root / "data" / "processed" / "val"
        cls.explain_dir = project_root / "models" / "explainability"
        cls.explain_dir.mkdir(parents=True, exist_ok=True)

    def setUp(self):
        # Create a fresh MobileNetV3-Small instance for isolated unit tests
        self.model = build_mobilenet_v3_small(num_classes=5, pretrained=False)
        self.model.eval()

    def test_01_gradcam_initialization_and_layer_identification(self):
        """Verifies GradCAM automatically identifies model.features[-1] and manages hooks."""
        explainer = GradCAM(model=self.model)
        # Verify target layer is the final Conv2dNormActivation of MobileNetV3-Small
        self.assertIs(explainer.target_layer, self.model.features[-1])
        self.assertEqual(len(explainer._hooks), 0, "Hooks should be empty prior to execution.")

    def test_02_heatmap_generation_shape_and_range(self):
        """Verifies coarse heatmap shape, finite values, and value range [0.0, 1.0]."""
        explainer = GradCAM(model=self.model)
        dummy_input = torch.randn(1, 3, 224, 224)

        heatmap = explainer.generate_heatmap(dummy_input, target_class=0)

        # 1. Shape check: MobileNetV3-Small features[-1] outputs (576, 7, 7)
        self.assertIsInstance(heatmap, np.ndarray)
        self.assertEqual(heatmap.shape, (7, 7), f"Expected (7, 7) feature heatmap, got {heatmap.shape}")

        # 2. Finite value check (no NaNs, no Infs)
        self.assertTrue(np.all(np.isfinite(heatmap)), "Heatmap contains non-finite values (NaN or Inf).")

        # 3. Normalized range check [0.0, 1.0]
        self.assertGreaterEqual(float(heatmap.min()), 0.0)
        self.assertLessEqual(float(heatmap.max()), 1.0)

        # 4. Memory leak safeguard: hooks must be removed after execution
        self.assertEqual(len(explainer._hooks), 0, "Hooks were not removed after heatmap generation.")

    def test_03_overlay_dimensions_and_immutability(self):
        """Verifies overlay output matches original image shape and input is not mutated."""
        orig_h, orig_w = 312, 428  # Non-square arbitrary dimensions
        original_img = np.random.randint(0, 256, (orig_h, orig_w, 3), dtype=np.uint8)
        original_copy = original_img.copy()

        dummy_heatmap = np.random.uniform(0.0, 1.0, (7, 7)).astype(np.float32)

        overlay = overlay_heatmap(dummy_heatmap, original_img, alpha=0.4)

        # 1. Output dimensions match original dimensions exactly
        self.assertEqual(overlay.shape, (orig_h, orig_w, 3))
        self.assertEqual(overlay.dtype, np.uint8)

        # 2. Input immutability check
        self.assertTrue(
            np.array_equal(original_img, original_copy),
            "Original image was modified in-place by overlay_heatmap!"
        )

        # 3. Finite valid pixel values
        self.assertTrue(np.all(overlay >= 0) and np.all(overlay <= 255))

    def test_04_device_handling_cpu_and_cuda(self):
        """Verifies Grad-CAM executes correctly on CPU and CUDA (if available)."""
        # Test on CPU
        model_cpu = build_mobilenet_v3_small(num_classes=5, pretrained=False).to("cpu")
        model_cpu.eval()
        explainer_cpu = GradCAM(model=model_cpu)
        input_cpu = torch.randn(1, 3, 224, 224, device="cpu")
        hm_cpu = explainer_cpu.generate_heatmap(input_cpu, target_class=1)
        self.assertEqual(hm_cpu.shape, (7, 7))

        # Test on CUDA if supported
        if torch.cuda.is_available():
            model_cuda = build_mobilenet_v3_small(num_classes=5, pretrained=False).to("cuda")
            model_cuda.eval()
            explainer_cuda = GradCAM(model=model_cuda)
            input_cuda = torch.randn(1, 3, 224, 224, device="cuda")
            hm_cuda = explainer_cuda.generate_heatmap(input_cuda, target_class=1)
            self.assertEqual(hm_cuda.shape, (7, 7))
            self.assertTrue(np.all(np.isfinite(hm_cuda)))

    def test_05_model_weights_immutability(self):
        """Verifies that running Grad-CAM does not modify model parameters."""
        # Record parameter hashes before Grad-CAM
        weights_before = [p.clone().detach().cpu() for p in self.model.parameters()]

        explainer = GradCAM(model=self.model)
        dummy_input = torch.randn(1, 3, 224, 224)
        _ = explainer.generate_heatmap(dummy_input, target_class=2)

        # Verify each parameter is identical
        for p_before, p_after in zip(weights_before, self.model.parameters()):
            self.assertTrue(
                torch.equal(p_before, p_after.detach().cpu()),
                "Model parameter was altered during Grad-CAM backpropagation!"
            )

    def test_06_explain_image_with_validation_samples(self):
        """Integration test: runs explain_image on a real validation image using trained best_model.pth."""
        if not self.model_path.exists():
            self.skipTest(f"Checkpoint not found at {self.model_path}")

        # Find first validation image across any class folder
        val_images = list(self.val_dir.glob("*/*.JPG")) + list(self.val_dir.glob("*/*.jpg"))
        if not val_images:
            self.skipTest("No validation images found in data/processed/val")

        sample_img_path = val_images[0]
        model, checkpoint = load_checkpoint(self.model_path, device=self.device)
        class_to_idx = checkpoint.get('class_to_idx', {})
        class_names = [k for k, v in sorted(class_to_idx.items(), key=lambda item: item[1])]

        results = explain_image(
            model=model,
            image_input=sample_img_path,
            class_names=class_names,
            device=self.device
        )

        self.assertIn('original_image', results)
        self.assertIn('heatmap_full', results)
        self.assertIn('overlay', results)
        self.assertIn('predicted_class_idx', results)
        self.assertIn('confidence', results)

        orig_shape = results['original_image'].shape
        self.assertEqual(results['heatmap_full'].shape, orig_shape[:2])
        self.assertEqual(results['overlay'].shape, orig_shape)
        self.assertGreaterEqual(results['confidence'], 0.0)
        self.assertLessEqual(results['confidence'], 1.0)

        # Test artifact export
        test_out_path = self.explain_dir / "test_sample_gradcam.png"
        save_gradcam_visualization(results, test_out_path)
        self.assertTrue(test_out_path.exists(), f"Failed to save {test_out_path}")
        self.assertGreater(test_out_path.stat().st_size, 0, "Exported visualization is empty.")


if __name__ == "__main__":
    unittest.main()

