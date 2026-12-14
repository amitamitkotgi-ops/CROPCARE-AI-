"""
CROPCARE AI - MobileNetV3-Small Model Architecture & Checkpoint Management
Module: app.ml.model

Defines the MobileNetV3-Small transfer learning architecture, head replacement,
freeze/unfreeze utilities for two-stage training, and checkpoint serialization.
"""

from pathlib import Path
from typing import Dict, Any, Optional, Tuple
import torch
import torch.nn as nn
import torchvision.models as models
from torchvision.models import MobileNet_V3_Small_Weights


def build_mobilenet_v3_small(
    num_classes: int = 5,
    pretrained: bool = True,
    freeze_backbone: bool = False
) -> nn.Module:
    """
    Constructs a MobileNetV3-Small network with a custom classifier head.
    
    The pre-trained ImageNet backbone ends at a 1024-dimensional feature vector.
    The final classification layer is replaced with a Linear projection to `num_classes`.
    
    Args:
        num_classes: Number of disease target classes (default 5 for CROPCARE AI).
        pretrained: Whether to load ImageNet pre-trained weights.
        freeze_backbone: Whether to freeze feature extraction layers (Stage 1).
        
    Returns:
        PyTorch nn.Module instance.
    """
    if pretrained:
        weights = MobileNet_V3_Small_Weights.DEFAULT
        model = models.mobilenet_v3_small(weights=weights)
    else:
        model = models.mobilenet_v3_small(weights=None)
        
    # MobileNetV3-Small classifier structure:
    # (0): Linear(576, 1024)
    # (1): Hardswish()
    # (2): Dropout(p=0.2)
    # (3): Linear(1024, 1000) -> replace with Linear(1024, num_classes)
    in_features = model.classifier[3].in_features
    model.classifier[3] = nn.Linear(in_features=in_features, out_features=num_classes)
    
    # Initialize the new classifier layer weights using Kaiming normal
    nn.init.kaiming_normal_(model.classifier[3].weight, nonlinearity='linear')
    if model.classifier[3].bias is not None:
        nn.init.zeros_(model.classifier[3].bias)
        
    if freeze_backbone:
        set_backbone_trainable(model, trainable=False)
        
    return model


def set_backbone_trainable(model: nn.Module, trainable: bool = True) -> None:
    """
    Enables or disables gradient tracking for the convolutional backbone (`model.features`).
    Used to switch between Stage 1 (frozen head training) and Stage 2 (end-to-end fine-tuning).
    """
    for param in model.features.parameters():
        param.requires_grad = trainable


def count_parameters(model: nn.Module) -> Tuple[int, int]:
    """
    Returns (trainable_parameters, total_parameters).
    """
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return trainable, total


def save_checkpoint(
    filepath: Path,
    model: nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Optional[Any] = None,
    epoch: Optional[int] = None,
    metrics: Optional[Dict[str, Any]] = None,
    class_to_idx: Optional[Dict[str, int]] = None,
    extra_meta: Optional[Dict[str, Any]] = None
) -> None:
    """
    Serializes a complete model checkpoint with state dictionaries and training metadata.
    """
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)
    
    # Extract raw model state if wrapped in DataParallel
    model_state = model.module.state_dict() if hasattr(model, 'module') else model.state_dict()
    
    checkpoint = {
        'model_state_dict': model_state,
        'model_name': 'mobilenet_v3_small',
        'num_classes': len(class_to_idx) if class_to_idx else 5,
        'class_to_idx': class_to_idx,
        'epoch': epoch,
        'metrics': metrics,
        'extra_meta': extra_meta or {}
    }
    
    if optimizer is not None:
        checkpoint['optimizer_state_dict'] = optimizer.state_dict()
    if scheduler is not None:
        checkpoint['scheduler_state_dict'] = scheduler.state_dict()
        
    torch.save(checkpoint, filepath)


def load_checkpoint(
    filepath: Path,
    model: Optional[nn.Module] = None,
    device: str = "cpu"
) -> Tuple[nn.Module, Dict[str, Any]]:
    """
    Deserializes a saved checkpoint and loads its weights into the model.
    If no model is provided, instantiates a new MobileNetV3-Small architecture.
    """
    filepath = Path(filepath)
    if not filepath.exists():
        raise FileNotFoundError(f"Checkpoint not found at '{filepath}'")
        
    checkpoint = torch.load(filepath, map_location=device)
    
    if model is None:
        num_classes = checkpoint.get('num_classes', 5)
        model = build_mobilenet_v3_small(num_classes=num_classes, pretrained=False)
        
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    
    return model, checkpoint

