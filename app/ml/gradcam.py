"""
CROPCARE AI - Grad-CAM (Gradient-Weighted Class Activation Mapping) Engine
Module: app.ml.gradcam

Provides visual explainability for MobileNetV3-Small plant disease classifications.
Highlights visual regions driving model decisions without modifying model weights.
Strictly adheres to XAI principles: maps represent feature importance / model attention,
not biological lesion segmentation boundaries.
"""

import sys
import os
from pathlib import Path

# Ensure project root is in sys.path when invoked directly as a script
project_root = Path(__file__).resolve().parent.parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from typing import Dict, Any, Tuple, List, Optional, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
import cv2

# Set non-interactive matplotlib backend
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from app.ml.dataset import get_transforms


class GradCAM:
    """
    Grad-CAM implementation for convolutional neural networks using PyTorch hooks.
    Targeted specifically for the final feature layer of MobileNetV3-Small (model.features[-1]).
    """

    def __init__(
        self,
        model: nn.Module,
        target_layer: Optional[nn.Module] = None
    ):
        """
        Initializes the GradCAM explainer.
        
        Args:
            model: PyTorch model (e.g. MobileNetV3-Small)
            target_layer: Specific Conv module. Defaults to model.features[-1].
        """
        self.model = model
        if target_layer is None:
            if hasattr(model, 'features') and len(model.features) > 0:
                self.target_layer = model.features[-1]
            else:
                raise ValueError("Target layer could not be inferred automatically from model.features.")
        else:
            self.target_layer = target_layer

        self.activations: Optional[torch.Tensor] = None
        self.gradients: Optional[torch.Tensor] = None
        self._hooks: List[torch.utils.hooks.RemovableHandle] = []

    def _forward_hook(self, module: nn.Module, input: Tuple[torch.Tensor], output: torch.Tensor) -> None:
        self.activations = output

    def _backward_hook(
        self,
        module: nn.Module,
        grad_input: Tuple[torch.Tensor, ...],
        grad_output: Tuple[torch.Tensor, ...]
    ) -> None:
        self.gradients = grad_output[0]

    def _register_hooks(self) -> None:
        """Attaches forward and backward hooks to the target layer."""
        self._remove_hooks()
        h_fwd = self.target_layer.register_forward_hook(self._forward_hook)
        h_bwd = self.target_layer.register_full_backward_hook(self._backward_hook)
        self._hooks = [h_fwd, h_bwd]

    def _remove_hooks(self) -> None:
        """Safely deregisters any active hooks to prevent memory leaks."""
        for hook in self._hooks:
            hook.remove()
        self._hooks.clear()

    def generate_heatmap(
        self,
        input_tensor: torch.Tensor,
        target_class: Optional[int] = None
    ) -> np.ndarray:
        """
        Generates a 2D Grad-CAM heatmap for a single input tensor.
        
        Args:
            input_tensor: Tensor of shape (1, 3, H, W) or (3, H, W).
            target_class: Target class index. If None, highest predicted class is used.
            
        Returns:
            np.ndarray: 2D float32 heatmap with values normalized to [0.0, 1.0].
        """
        if input_tensor.dim() == 3:
            input_tensor = input_tensor.unsqueeze(0)
        elif input_tensor.dim() != 4 or input_tensor.size(0) != 1:
            raise ValueError(f"Expected input_tensor of shape (1, 3, H, W) or (3, H, W), got {input_tensor.shape}")

        device = next(self.model.parameters()).device
        # Prepare input: ensure input tensor is detached, placed on target device, and requires grad
        tensor = input_tensor.to(device).detach().clone().requires_grad_(True)

        was_training = self.model.training
        self.model.eval()

        self._register_hooks()
        try:
            self.model.zero_grad()
            logits = self.model(tensor)

            if target_class is None:
                target_class = int(logits.argmax(dim=1).item())

            score = logits[0, target_class]
            score.backward(retain_graph=False)

            if self.activations is None or self.gradients is None:
                raise RuntimeError("Grad-CAM hooks failed to capture activations or gradients.")

            # Spatial Global Average Pooling on gradients across height and width
            weights = self.gradients.mean(dim=(2, 3), keepdim=True)  # (1, C, 1, 1)

            # Linear combination of forward feature maps weighted by alpha gradients
            cam = (weights * self.activations).sum(dim=1, keepdim=True)  # (1, 1, H, W)

            # ReLU: retain only features that contribute positively to the target class
            cam = F.relu(cam)

            # Convert to numpy 2D array
            cam_np = cam.squeeze().detach().cpu().numpy()

            # Normalize to [0.0, 1.0]
            max_val = float(cam_np.max())
            min_val = float(cam_np.min())
            if max_val - min_val > 1e-8:
                heatmap = (cam_np - min_val) / (max_val - min_val)
            else:
                heatmap = np.zeros_like(cam_np, dtype=np.float32)

            return heatmap.astype(np.float32)

        finally:
            self._remove_hooks()
            self.model.zero_grad()
            if was_training:
                self.model.train()


def overlay_heatmap(
    heatmap: np.ndarray,
    original_image: np.ndarray,
    alpha: float = 0.4,
    colormap: int = cv2.COLORMAP_JET
) -> np.ndarray:
    """
    Overlays a 2D Grad-CAM heatmap onto the original RGB image.
    
    Args:
        heatmap: 2D float32 or uint8 array of shape (H_feat, W_feat) with values in [0, 1] or [0, 255].
        original_image: 3D uint8 array of shape (H_orig, W_orig, 3) in RGB format.
        alpha: Blend ratio for heatmap overlay (0.0 = original image only, 1.0 = heatmap only).
        colormap: OpenCV colormap constant (e.g. cv2.COLORMAP_JET).
        
    Returns:
        np.ndarray: Blended RGB uint8 image of shape (H_orig, W_orig, 3).
    """
    if original_image.ndim != 3 or original_image.shape[2] != 3:
        raise ValueError(f"original_image must be of shape (H, W, 3), got {original_image.shape}")

    orig_h, orig_w = original_image.shape[:2]

    # Ensure original_image is not mutated
    img_copy = original_image.copy()

    # Normalize heatmap to [0.0, 1.0] if needed
    heatmap_norm = heatmap.astype(np.float32)
    if heatmap_norm.max() > 1.0:
        heatmap_norm = heatmap_norm / 255.0
    heatmap_norm = np.clip(heatmap_norm, 0.0, 1.0)

    # Resize heatmap to match original image dimensions using bilinear interpolation
    heatmap_resized = cv2.resize(heatmap_norm, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)

    # Convert to 8-bit uint8 representation [0, 255]
    heatmap_uint8 = np.uint8(255 * heatmap_resized)

    # Apply colormap (cv2 outputs BGR)
    colored_bgr = cv2.applyColorMap(heatmap_uint8, colormap)

    # Convert colormap BGR to RGB
    colored_rgb = cv2.cvtColor(colored_bgr, cv2.COLOR_BGR2RGB)

    # Blend original RGB and colored RGB heatmap
    blended = np.clip(alpha * colored_rgb + (1.0 - alpha) * img_copy, 0, 255).astype(np.uint8)

    return blended


def explain_image(
    model: nn.Module,
    image_input: Union[str, Path, np.ndarray, Image.Image],
    target_class: Optional[int] = None,
    class_names: Optional[List[str]] = None,
    alpha: float = 0.4,
    device: Optional[torch.device] = None
) -> Dict[str, Any]:
    """
    End-to-end explanation pipeline for an input image.
    
    Args:
        model: Loaded PyTorch MobileNetV3-Small model
        image_input: File path, numpy array (RGB uint8), or PIL Image
        target_class: Specific class to explain (defaults to model prediction)
        class_names: List of class names sorted by class index
        alpha: Blending weight for heatmap overlay
        device: Torch device (defaults to model's device)
        
    Returns:
        Dictionary containing:
            - 'original_image': np.ndarray (RGB uint8, original dimensions)
            - 'heatmap_coarse': np.ndarray (2D float32, native feature dimensions)
            - 'heatmap_full': np.ndarray (2D float32, resized to original dimensions)
            - 'overlay': np.ndarray (RGB uint8, blended overlay at original dimensions)
            - 'predicted_class_idx': int
            - 'predicted_class_name': str
            - 'target_class_idx': int
            - 'target_class_name': str
            - 'confidence': float
            - 'probabilities': Dict[str, float]
    """
    if device is None:
        device = next(model.parameters()).device

    # 1. Load and prepare original image
    if isinstance(image_input, (str, Path)):
        img_path = Path(image_input)
        if not img_path.exists():
            raise FileNotFoundError(f"Input image not found at '{img_path}'")
        pil_img = Image.open(str(img_path)).convert("RGB")
        original_rgb = np.array(pil_img, dtype=np.uint8)
    elif isinstance(image_input, Image.Image):
        pil_img = image_input.convert("RGB")
        original_rgb = np.array(pil_img, dtype=np.uint8)
    elif isinstance(image_input, np.ndarray):
        original_rgb = image_input.copy()
        pil_img = Image.fromarray(original_rgb)
    else:
        raise TypeError(f"Unsupported image input type: {type(image_input)}")

    # 2. Preprocess with approved evaluation transform (Resize 256, CenterCrop 224, Normalize)
    _, eval_transform = get_transforms()
    tensor = eval_transform(pil_img).unsqueeze(0).to(device)

    # 3. Model inference to obtain prediction and class probabilities
    model.eval()
    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1).squeeze().cpu().numpy()
        pred_idx = int(np.argmax(probs))
        confidence = float(probs[pred_idx])

    if target_class is None:
        target_idx = pred_idx
    else:
        target_idx = int(target_class)

    # Class name resolution
    if class_names is not None and 0 <= pred_idx < len(class_names):
        pred_name = class_names[pred_idx]
        target_name = class_names[target_idx]
        prob_dict = {class_names[i]: float(probs[i]) for i in range(len(class_names))}
    else:
        pred_name = f"Class_{pred_idx}"
        target_name = f"Class_{target_idx}"
        prob_dict = {f"Class_{i}": float(probs[i]) for i in range(len(probs))}

    # 4. Generate Grad-CAM heatmap
    explainer = GradCAM(model=model)
    coarse_heatmap = explainer.generate_heatmap(input_tensor=tensor, target_class=target_idx)

    # Resize heatmap to original image resolution for accurate reporting
    orig_h, orig_w = original_rgb.shape[:2]
    full_heatmap = cv2.resize(coarse_heatmap, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)

    # 5. Generate visual overlay on original image
    overlay = overlay_heatmap(full_heatmap, original_rgb, alpha=alpha)

    return {
        'original_image': original_rgb,
        'heatmap_coarse': coarse_heatmap,
        'heatmap_full': full_heatmap,
        'overlay': overlay,
        'predicted_class_idx': pred_idx,
        'predicted_class_name': pred_name,
        'target_class_idx': target_idx,
        'target_class_name': target_name,
        'confidence': confidence,
        'probabilities': prob_dict
    }


def save_gradcam_visualization(
    results: Dict[str, Any],
    output_path: Union[str, Path],
    title: Optional[str] = None
) -> None:
    """
    Renders and saves a clean 3-panel explainability figure:
    [Original Image | Grad-CAM Attention Map | Blended Overlay]
    
    Includes prominent disclaimer: Feature Importance / Attention Map (not lesion segmentation).
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    orig = results['original_image']
    heatmap = results['heatmap_full']
    overlay = results['overlay']

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    # Panel 1: Original Image
    axes[0].imshow(orig)
    axes[0].set_title(f"Original Leaf Image ({orig.shape[1]}x{orig.shape[0]})", fontsize=11, fontweight='bold')
    axes[0].axis('off')

    # Panel 2: Heatmap
    im2 = axes[1].imshow(heatmap, cmap='jet', vmin=0.0, vmax=1.0)
    axes[1].set_title("Grad-CAM Feature Activation", fontsize=11, fontweight='bold')
    axes[1].axis('off')
    fig.colorbar(im2, ax=axes[1], fraction=0.046, pad=0.04)

    # Panel 3: Overlay
    axes[2].imshow(overlay)
    pred_label = results.get('predicted_class_name', 'Unknown')
    conf = results.get('confidence', 0.0)
    axes[2].set_title(f"Overlay: {pred_label}\nConfidence: {conf*100:.1f}%", fontsize=11, fontweight='bold')
    axes[2].axis('off')

    if title is None:
        title = f"CROPCARE AI Explainability Analysis - {pred_label}"
    fig.suptitle(
        f"{title}\n[Note: Model Attention Map indicating feature importance, not biological lesion boundaries]",
        fontsize=12,
        fontweight='bold',
        y=1.03
    )

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close(fig)

