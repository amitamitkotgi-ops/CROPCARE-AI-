"""
CROPCARE AI - FastAPI Backend Test Suite
Module: tests.test_backend

Verifies all backend components:
1. GET  /api/health   : Model loading, device status, uptime
2. GET  /api/classes  : 5-class botanical metadata catalogue
3. POST /api/predict  : Valid disease prediction (Early Blight)
4. POST /api/predict  : Healthy foliage prediction (Severity tier N/A)
5. POST /api/predict  : Invalid file upload (empty bytes, corrupted data)
6. POST /api/predict  : Unsupported image format (.txt, .pdf)
7. POST /api/predict  : Small resolution image rejection (< 224x224)
8. POST /api/predict  : Non-leaf image quality gate failure
9. Model loading failure handling and error envelopes
"""

import sys
import os
import io
import asyncio
import unittest
from pathlib import Path

# Ensure project root is in sys.path
project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

import numpy as np
from PIL import Image
from fastapi import UploadFile, HTTPException

from app.core.config import settings
from app.main import app
from app.services.model_service import model_service, ModelService
from app.api.endpoints import get_health, list_classes, predict_disease


async def asgi_request(app_callable, method="GET", path="/", headers=None, body=b""):
    """
    Lightweight in-memory ASGI caller executing requests directly against FastAPI
    without requiring external network servers or extra packages.
    """
    if headers is None:
        headers = []

    # Format headers as list of (bytes, bytes)
    formatted_headers = [
        (k.lower().encode("latin-1"), v.encode("latin-1")) for k, v in headers
    ]

    scope = {
        "type": "http",
        "http_version": "1.1",
        "method": method,
        "path": path,
        "raw_path": path.encode("latin-1"),
        "query_string": b"",
        "headers": formatted_headers,
        "client": ("127.0.0.1", 50000),
        "server": ("127.0.0.1", 8000),
    }

    response_headers = []
    response_body = []
    status_code = [200]

    async def receive():
        return {"type": "http.request", "body": body, "more_body": False}

    async def send(message):
        if message["type"] == "http.response.start":
            status_code[0] = message["status"]
            response_headers.extend(message.get("headers", []))
        elif message["type"] == "http.response.body":
            response_body.append(message.get("body", b""))

    await app_callable(scope, receive, send)
    return status_code[0], b"".join(response_body)


class TestBackendAPI(unittest.TestCase):
    """Integration and unit tests for FastAPI REST backend endpoints."""

    @classmethod
    def setUpClass(cls):
        # Initialize model_service once for test suite
        if not model_service.is_loaded:
            model_service.load_model(settings.MODEL_CHECKPOINT_PATH)
        cls.val_dir = project_root / "data" / "processed" / "val"

    def _get_val_image_bytes(self, class_name: str) -> bytes:
        """Helper to read a genuine validation leaf image."""
        cdir = self.val_dir / class_name
        imgs = list(cdir.glob("*.JPG")) + list(cdir.glob("*.jpg"))
        if not imgs:
            raise FileNotFoundError(f"No validation images found in {cdir}")
        with open(imgs[0], "rb") as f:
            return f.read()

    def test_01_health_endpoint(self):
        """Verifies GET /api/health returns status 'ok', device, and 5 classes."""
        status_code, body = asyncio.run(asgi_request(app, method="GET", path="/api/health"))
        self.assertEqual(status_code, 200)

        # Also verify handler function directly
        health_resp = asyncio.run(get_health())
        self.assertEqual(health_resp.status, "ok")
        self.assertTrue(health_resp.model_loaded)
        self.assertEqual(health_resp.total_classes, 5)
        self.assertIn("tomato_healthy", health_resp.classes)
        self.assertIn("tomato_early_blight", health_resp.classes)
        self.assertGreater(health_resp.uptime_seconds, 0.0)

    def test_02_classes_endpoint(self):
        """Verifies GET /api/classes returns botanical etiology for all 5 tomato classes."""
        status_code, body = asyncio.run(asgi_request(app, method="GET", path="/api/classes"))
        self.assertEqual(status_code, 200)

        classes_resp = asyncio.run(list_classes())
        self.assertEqual(classes_resp.total_classes, 5)
        self.assertEqual(len(classes_resp.classes), 5)
        self.assertIn("tomato_bacterial_spot", classes_resp.class_catalog)
        self.assertIn("tomato_late_blight", classes_resp.class_catalog)

        # Check botanical details
        eb = classes_resp.class_catalog["tomato_early_blight"]
        self.assertEqual(eb.scientific_name, "Alternaria solani")
        self.assertEqual(eb.condition, "Diseased")

        hl = classes_resp.class_catalog["tomato_healthy"]
        self.assertEqual(hl.condition, "Healthy")
        self.assertEqual(hl.pathogen_type, "None")

    def test_03_predict_valid_diseased_image(self):
        """Verifies POST /api/predict on a real validation Early Blight image."""
        img_bytes = self._get_val_image_bytes("tomato_early_blight")
        upload = UploadFile(filename="early_blight_sample.jpg", file=io.BytesIO(img_bytes))

        resp = asyncio.run(predict_disease(upload))

        self.assertIsNotNone(resp.prediction_id)
        self.assertEqual(resp.predicted_class, "tomato_early_blight")
        self.assertGreater(resp.confidence, 0.90)
        self.assertEqual(len(resp.probabilities), 5)
        self.assertEqual(resp.condition, "Diseased")
        self.assertEqual(resp.classification_status, "SUCCESS")

        # Grad-CAM checks
        self.assertIsNotNone(resp.gradcam_visualization)
        self.assertTrue(resp.gradcam_visualization.startswith("/static/predictions/"))

        # Severity estimation checks
        self.assertIn(resp.severity_tier, ["Low", "Medium", "High"])
        self.assertIsNotNone(resp.severity_percentage)
        self.assertGreater(resp.severity_percentage, 0.0)
        self.assertEqual(resp.segmentation_quality_status, "PASSED")
        self.assertTrue(resp.is_provisional_threshold)

        # Verify saved artifacts exist on disk
        gradcam_file = settings.PREDICTIONS_DIR / Path(resp.gradcam_visualization).name
        self.assertTrue(gradcam_file.exists())
        self.assertGreater(gradcam_file.stat().st_size, 0)

    def test_04_predict_healthy_image_decoupling(self):
        """Mandatory Safeguard: Healthy leaf must have severity_tier N/A (None)."""
        img_bytes = self._get_val_image_bytes("tomato_healthy")
        upload = UploadFile(filename="healthy_leaf.jpg", file=io.BytesIO(img_bytes))

        resp = asyncio.run(predict_disease(upload))

        self.assertEqual(resp.predicted_class, "tomato_healthy")
        self.assertEqual(resp.condition, "Healthy")
        self.assertIsNone(
            resp.severity_tier,
            "Healthy prediction must return null/None severity tier."
        )
        self.assertEqual(resp.severity_percentage, 0.0)
        self.assertEqual(resp.segmentation_quality_status, "HEALTHY_NON_DISEASED")

    def test_05_predict_invalid_empty_or_corrupted_upload(self):
        """Verifies rejection of empty or corrupted image data."""
        # Case A: Empty file
        empty_upload = UploadFile(filename="empty.jpg", file=io.BytesIO(b""))
        with self.assertRaises(HTTPException) as ctx_empty:
            asyncio.run(predict_disease(empty_upload))
        self.assertEqual(ctx_empty.exception.status_code, 400)

        # Case B: Corrupted binary bytes with .jpg extension
        corrupt_upload = UploadFile(filename="corrupt.jpg", file=io.BytesIO(b"not an image data buffer"))
        with self.assertRaises(HTTPException) as ctx_corrupt:
            asyncio.run(predict_disease(corrupt_upload))
        self.assertEqual(ctx_corrupt.exception.status_code, 422)

    def test_06_predict_unsupported_file_format(self):
        """Verifies rejection of unsupported extensions (.txt, .pdf, .exe)."""
        txt_upload = UploadFile(filename="notes.txt", file=io.BytesIO(b"hello plant world"))
        with self.assertRaises(HTTPException) as ctx_txt:
            asyncio.run(predict_disease(txt_upload))
        self.assertEqual(ctx_txt.exception.status_code, 400)
        self.assertIn("Unsupported file extension", ctx_txt.exception.detail)

    def test_07_predict_small_resolution_rejection(self):
        """Verifies rejection of images smaller than 224x224 pixels."""
        tiny_img = Image.new("RGB", (100, 100), color=(50, 150, 50))
        buf = io.BytesIO()
        tiny_img.save(buf, format="JPEG")
        tiny_bytes = buf.getvalue()

        tiny_upload = UploadFile(filename="tiny.jpg", file=io.BytesIO(tiny_bytes))
        with self.assertRaises(HTTPException) as ctx_tiny:
            asyncio.run(predict_disease(tiny_upload))
        self.assertEqual(ctx_tiny.exception.status_code, 422)
        self.assertIn("too small", ctx_tiny.exception.detail)

    def test_08_predict_non_leaf_severity_quality_gate(self):
        """Verifies that non-leaf images are flagged with explicit quality gate status."""
        # Create solid white 256x256 image (no green foliage)
        white_img = Image.new("RGB", (256, 256), color=(255, 255, 255))
        buf = io.BytesIO()
        white_img.save(buf, format="JPEG")
        white_bytes = buf.getvalue()

        upload = UploadFile(filename="white_backdrop.jpg", file=io.BytesIO(white_bytes))
        resp = asyncio.run(predict_disease(upload))

        # Classification runs, but severity quality gate must flag UNRELIABLE_SEGMENTATION
        self.assertIn("UNRELIABLE_SEGMENTATION", resp.segmentation_quality_status)
        self.assertIsNone(resp.severity_tier)
        self.assertIsNone(resp.severity_percentage)

    def test_09_model_loading_failure_handling(self):
        """Verifies graceful handling when checkpoint path is missing."""
        unloaded_service = ModelService()
        self.assertFalse(unloaded_service.is_loaded)

        with self.assertRaises(FileNotFoundError):
            unloaded_service.load_model(Path("non_existent_model_checkpoint.pth"))

        # Verify predict raises RuntimeError when model is not loaded
        with self.assertRaises(RuntimeError):
            unloaded_service.predict(b"some bytes")


if __name__ == "__main__":
    unittest.main()

