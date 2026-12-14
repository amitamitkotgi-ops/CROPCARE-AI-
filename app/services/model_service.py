"""
CROPCARE AI - Model Lifecycle & Diagnostic Inference Service
Module: app.services.model_service

Manages the lifecycle of the trained MobileNetV3-Small classifier:
- Singleton initialization and warmup during FastAPI application lifespan.
- Thread-safe, non-mutating forward evaluation under torch.inference_mode.
- Orchestrates multi-modal visual inference: Classification, Grad-CAM, and Severity Estimation.
- Provides botanical metadata cataloging for all supported tomato disease classes.
"""

import sys
import io
import time
import uuid
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple

# Ensure project root is in sys.path
project_root = Path(__file__).resolve().parent.parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

from app.core.config import settings
from app.api.schemas import PredictionResponse, ClassInfo
from app.ml.dataset import get_transforms
from app.ml.model import load_checkpoint
from app.ml.gradcam import explain_image, save_gradcam_visualization
from app.ml.severity import (
    SeverityConfig,
    calculate_disease_severity,
    save_severity_analysis_figure
)


CLASS_BOTANICAL_CATALOG: Dict[str, Dict[str, Any]] = {
    "tomato_bacterial_spot": {
        "index": 0,
        "common_name": "Bacterial Spot",
        "scientific_name": "Xanthomonas perforans / Xanthomonas vesicatoria",
        "pathogen_type": "Bacterium",
        "condition": "Diseased"
    },
    "tomato_early_blight": {
        "index": 1,
        "common_name": "Early Blight",
        "scientific_name": "Alternaria solani",
        "pathogen_type": "Fungus",
        "condition": "Diseased"
    },
    "tomato_healthy": {
        "index": 2,
        "common_name": "Healthy Tomato Foliage",
        "scientific_name": "Solanum lycopersicum",
        "pathogen_type": "None",
        "condition": "Healthy"
    },
    "tomato_late_blight": {
        "index": 3,
        "common_name": "Late Blight",
        "scientific_name": "Phytophthora infestans",
        "pathogen_type": "Oomycete / Fungus-like",
        "condition": "Diseased"
    },
    "tomato_septoria_leaf_spot": {
        "index": 4,
        "common_name": "Septoria Leaf Spot",
        "scientific_name": "Septoria lycopersici",
        "pathogen_type": "Fungus",
        "condition": "Diseased"
    }
}


class ModelService:
    """
    Singleton service encapsulating model lifecycle, memory management,
    and diagnostic inference pipelines.
    """

    def __init__(self):
        self.model: Optional[nn.Module] = None
        self.checkpoint: Optional[Dict[str, Any]] = None
        self.class_to_idx: Dict[str, int] = {}
        self.class_names: List[str] = []
        self.device: torch.device = torch.device("cpu")
        self.severity_config: SeverityConfig = SeverityConfig()
        self.start_time: float = time.time()
        self.is_loaded: bool = False

    def load_model(self, checkpoint_path: Optional[Path] = None) -> None:
        """
        Loads the trained MobileNetV3-Small checkpoint into memory once at startup.
        Supports automatic device placement (CUDA GPU when available, else CPU).
        """
        if checkpoint_path is None:
            checkpoint_path = settings.MODEL_CHECKPOINT_PATH

        checkpoint_path = Path(checkpoint_path)
        if not checkpoint_path.exists():
            raise FileNotFoundError(
                f"Model checkpoint not found at '{checkpoint_path}'. "
                "Ensure MobileNetV3-Small training has completed."
            )

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"[CROPCARE AI] Initializing ModelService on device: {self.device}")

        # Load weights and metadata
        self.model, self.checkpoint = load_checkpoint(checkpoint_path, device=self.device)
        self.model.eval()

        self.class_to_idx = self.checkpoint.get("class_to_idx", {})
        self.class_names = [k for k, v in sorted(self.class_to_idx.items(), key=lambda item: item[1])]

        # Load severity configuration
        self.severity_config = SeverityConfig.from_json(settings.SEVERITY_CONFIG_PATH)

        self.is_loaded = True
        print(f"[CROPCARE AI] Model loaded successfully (Epoch {self.checkpoint.get('epoch', 'N/A')}).")
        print(f"[CROPCARE AI] Registered classes: {self.class_names}")

    def get_uptime_seconds(self) -> float:
        """Returns service uptime in seconds."""
        return round(time.time() - self.start_time, 2)

    def validate_image_bytes(self, image_bytes: bytes) -> Image.Image:
        """
        Validates uploaded image data:
        - Non-empty byte buffer
        - Maximum size limit check
        - Valid decodable image headers (PIL)
        - Minimum resolution (≥ 224x224 pixels)

        Returns:
            Decoded PIL.Image in RGB format.
        """
        if not image_bytes or len(image_bytes) == 0:
            raise ValueError("Empty image payload received.")

        if len(image_bytes) > settings.MAX_UPLOAD_SIZE_BYTES:
            max_mb = settings.MAX_UPLOAD_SIZE_BYTES / (1024 * 1024)
            raise ValueError(f"Uploaded file exceeds maximum allowed size of {max_mb:.0f} MB.")

        try:
            pil_img = Image.open(io.BytesIO(image_bytes))
            pil_img.verify()  # Verify integrity
            # Re-open after verify (PIL design requirement)
            pil_img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        except Exception as e:
            raise ValueError(f"Unprocessable image file: {str(e)}")

        w, h = pil_img.size
        min_dim = settings.MIN_IMAGE_DIMENSION
        if w < min_dim or h < min_dim:
            raise ValueError(
                f"Image resolution ({w}x{h}) is too small. "
                f"Minimum resolution required is {min_dim}x{min_dim} pixels."
            )

        return pil_img

    def predict(self, image_bytes: bytes, filename: str = "upload.jpg") -> PredictionResponse:
        """
        Executes end-to-end multi-modal diagnostic inference on an uploaded leaf image:
        1. Deep Learning Classification (MobileNetV3-Small)
        2. Visual Attention Mapping (Grad-CAM)
        3. Quantitative Foliar Severity Estimation (OpenCV)
        """
        if not self.is_loaded or self.model is None:
            raise RuntimeError("ModelService is not loaded. Call load_model() before inference.")

        t_start = time.time()
        prediction_id = str(uuid.uuid4())

        # 1. Validation and Decoding
        pil_img = self.validate_image_bytes(image_bytes)
        img_w, img_h = pil_img.size
        img_rgb = np.array(pil_img, dtype=np.uint8)

        # 2. Preprocess & Classify
        _, eval_transform = get_transforms()
        tensor = eval_transform(pil_img).unsqueeze(0).to(self.device)

        with torch.inference_mode():
            logits = self.model(tensor)
            probs = torch.softmax(logits, dim=1).squeeze().cpu().numpy()
            pred_idx = int(np.argmax(probs))
            confidence = float(probs[pred_idx])

        pred_class = self.class_names[pred_idx]
        prob_dict = {
            self.class_names[i]: round(float(probs[i]), 6)
            for i in range(len(self.class_names))
        }

        # Botanical condition
        botanical_info = CLASS_BOTANICAL_CATALOG.get(pred_class, {})
        condition = botanical_info.get("condition", "Healthy" if "healthy" in pred_class else "Diseased")

        # 3. Grad-CAM Model Attention Generation
        gradcam_res = explain_image(
            model=self.model,
            image_input=pil_img,
            target_class=pred_idx,
            class_names=self.class_names,
            device=self.device
        )
        gradcam_filename = f"{prediction_id}_gradcam.png"
        gradcam_filepath = settings.PREDICTIONS_DIR / gradcam_filename
        save_gradcam_visualization(
            results=gradcam_res,
            output_path=gradcam_filepath,
            title=f"CROPCARE AI - {pred_class.replace('_', ' ').title()}"
        )
        gradcam_rel_uri = f"/static/predictions/{gradcam_filename}"

        # 4. Disease Severity Surface Area Estimation
        severity_res = calculate_disease_severity(
            image_rgb=img_rgb,
            predicted_class=pred_class,
            config=self.severity_config
        )

        severity_filename = f"{prediction_id}_severity.png"
        severity_filepath = settings.PREDICTIONS_DIR / severity_filename
        save_severity_analysis_figure(
            image_rgb=img_rgb,
            diagnosis=severity_res,
            output_path=severity_filepath
        )
        severity_rel_uri = f"/static/predictions/{severity_filename}"

        elapsed_ms = round((time.time() - t_start) * 1000.0, 2)

        return PredictionResponse(
            prediction_id=prediction_id,
            predicted_class=pred_class,
            confidence=round(confidence, 6),
            probabilities=prob_dict,
            classification_status="SUCCESS",
            condition=condition,
            gradcam_visualization=gradcam_rel_uri,
            severity_percentage=severity_res.get("affected_area_percentage"),
            severity_tier=severity_res.get("severity_tier"),
            segmentation_quality_status=severity_res.get("quality_status", "UNKNOWN"),
            is_provisional_threshold=severity_res.get("is_provisional_threshold", True),
            disclaimer=severity_res.get("disclaimer", self.severity_config.disclaimer),
            leaf_area_px=severity_res.get("leaf_area_px"),
            lesion_area_px=severity_res.get("lesion_area_px"),
            severity_visualization=severity_rel_uri,
            image_dimensions=(img_w, img_h),
            processing_time_ms=elapsed_ms
        )


# Global singleton instance
model_service = ModelService()

