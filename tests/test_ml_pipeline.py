"""
CROPCARE AI - Test Suite for ML Pipeline Components
Tests:
- Dataset loaders and class_to_idx mapping
- Dynamic class weight calculation
- MobileNetV3-Small architecture and output shape
- Backbone freeze/unfreeze transitions
- Checkpoint persistence and deserialization
- Synthetic GPU forward pass and memory check
Uses Python standard library unittest (no external packages required).
"""

import unittest
import tempfile
from pathlib import Path
import torch
import torch.nn as nn
from torchvision import datasets

from app.ml.dataset import get_transforms, calculate_class_weights, get_dataloaders
from app.ml.model import (
    build_mobilenet_v3_small,
    set_backbone_trainable,
    count_parameters,
    save_checkpoint,
    load_checkpoint
)


class TestMLPipeline(unittest.TestCase):

    def test_01_transforms_shape_and_norm(self):
        """Verify transforms instantiate properly."""
        train_tf, eval_tf = get_transforms()
        self.assertIsNotNone(train_tf)
        self.assertIsNotNone(eval_tf)

    def test_02_dataset_loaders_and_classes(self):
        """Verify processed datasets contain 5 classes with exact matching mappings."""
        processed_dir = Path("data/processed")
        if not (processed_dir / "train").exists():
            self.skipTest("Processed dataset not found; skipping dataset loader test.")

        train_loader, val_loader, test_loader, class_to_idx, class_weights = get_dataloaders(
            data_dir=processed_dir,
            batch_size=16,
            num_workers=0
        )

        self.assertEqual(len(class_to_idx), 5)
        expected_classes = [
            "tomato_bacterial_spot",
            "tomato_early_blight",
            "tomato_healthy",
            "tomato_late_blight",
            "tomato_septoria_leaf_spot"
        ]
        self.assertEqual(sorted(list(class_to_idx.keys())), expected_classes)
        self.assertIsNone(test_loader, "Test set must be isolated by default")

    def test_03_dynamic_class_weights_sum_and_order(self):
        """Verify that class weights sum to the number of classes (5.0)."""
        processed_dir = Path("data/processed")
        if not (processed_dir / "train").exists():
            self.skipTest("Processed dataset not found.")

        _, eval_tf = get_transforms()
        train_ds = datasets.ImageFolder(str(processed_dir / "train"), transform=eval_tf)
        weights = calculate_class_weights(train_ds)

        self.assertIsInstance(weights, torch.FloatTensor)
        self.assertEqual(len(weights), 5)
        self.assertAlmostEqual(weights.sum().item(), 5.0, places=2)

        # Minority class (tomato_early_blight) must have higher weight than majority
        idx_early_blight = train_ds.class_to_idx["tomato_early_blight"]
        idx_bacterial = train_ds.class_to_idx["tomato_bacterial_spot"]
        self.assertGreater(weights[idx_early_blight], weights[idx_bacterial])

    def test_04_mobilenet_v3_small_output_shape(self):
        """Verify model output shape is (batch_size, num_classes)."""
        model = build_mobilenet_v3_small(num_classes=5, pretrained=False)
        x = torch.randn(4, 3, 224, 224)
        model.eval()
        with torch.no_grad():
            out = model(x)
        self.assertEqual(out.shape, (4, 5))

    def test_05_backbone_freeze_unfreeze(self):
        """Verify parameters freeze in Stage 1 and unfreeze in Stage 2."""
        model = build_mobilenet_v3_small(num_classes=5, pretrained=False, freeze_backbone=True)
        trainable_s1, total_s1 = count_parameters(model)

        # In Stage 1, only classifier parameters are trainable
        self.assertLess(trainable_s1, total_s1)

        # Unfreeze for Stage 2
        set_backbone_trainable(model, trainable=True)
        trainable_s2, total_s2 = count_parameters(model)
        self.assertEqual(trainable_s2, total_s2)
        self.assertGreater(trainable_s2, trainable_s1)

    def test_06_checkpoint_save_and_load(self):
        """Verify checkpoint persistence and restoration."""
        model = build_mobilenet_v3_small(num_classes=5, pretrained=False)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        class_to_idx = {"cls_a": 0, "cls_b": 1, "cls_c": 2, "cls_d": 3, "cls_e": 4}

        with tempfile.TemporaryDirectory() as tmp_dir:
            ckpt_path = Path(tmp_dir) / "test_ckpt.pth"
            save_checkpoint(
                ckpt_path,
                model=model,
                optimizer=optimizer,
                epoch=3,
                metrics={"val_loss": 0.42, "val_acc": 0.91},
                class_to_idx=class_to_idx
            )
            self.assertTrue(ckpt_path.exists())

            loaded_model, ckpt = load_checkpoint(ckpt_path, device="cpu")
            self.assertEqual(ckpt["epoch"], 3)
            self.assertEqual(ckpt["class_to_idx"], class_to_idx)
            self.assertEqual(ckpt["metrics"]["val_loss"], 0.42)

            # Verify forward pass on restored model
            x = torch.randn(2, 3, 224, 224)
            loaded_model.eval()
            with torch.no_grad():
                out = loaded_model(x)
            self.assertEqual(out.shape, (2, 5))

    def test_07_gpu_forward_pass_and_memory(self):
        """Verify forward pass on CUDA GPU with memory monitoring."""
        if not torch.cuda.is_available():
            self.skipTest("CUDA not available; skipping GPU forward pass test.")

        device = torch.device("cuda")
        torch.cuda.reset_peak_memory_stats()

        # Load with pre-trained weights to verify full pipeline
        model = build_mobilenet_v3_small(num_classes=5, pretrained=True).to(device)
        model.eval()

        # Batch size 32 forward pass
        x = torch.randn(32, 3, 224, 224, device=device)
        with torch.no_grad():
            with torch.amp.autocast('cuda'):
                out = model(x)

        self.assertEqual(out.shape, (32, 5))

        peak_vram_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
        print(f"\n[GPU Test] Batch Size 32 Peak VRAM: {peak_vram_mb:.2f} MB")
        self.assertLess(peak_vram_mb, 2000.0)


if __name__ == "__main__":
    unittest.main()
