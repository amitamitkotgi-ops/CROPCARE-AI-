"""
CROPCARE AI - Dataset Loading & Preprocessing Pipeline
Module: app.ml.dataset

Provides PyTorch ImageFolder data loaders with agronomically safe augmentations,
ImageNet normalization, Windows-safe execution, and dynamic inverse-frequency class weights.
"""

import os
from pathlib import Path
from typing import Dict, Tuple, Optional
import pandas as pd
import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


# Standard ImageNet normalization parameters (required by MobileNetV3)
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
IMAGE_SIZE = (224, 224)


def get_transforms() -> Tuple[transforms.Compose, transforms.Compose]:
    """
    Constructs data transformations for training and evaluation.
    
    Training transformations are non-destructive and agronomically safe:
    - Random horizontal & vertical flips (leaf orientation is invariant).
    - Subtle rotation (+/- 15 degrees) simulating natural camera tilt.
    - Mild color jitter (10% brightness/contrast/saturation, 2% hue) to simulate
      lighting conditions without altering diagnostic chlorosis/necrosis colors.
      
    Returns:
        Tuple of (train_transform, eval_transform).
    """
    train_transform = transforms.Compose([
        transforms.Resize(IMAGE_SIZE),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.5),
        transforms.RandomRotation(degrees=15),
        transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1, hue=0.02),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
    ])

    eval_transform = transforms.Compose([
        transforms.Resize(IMAGE_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
    ])

    return train_transform, eval_transform


def calculate_class_weights(
    train_dataset: datasets.ImageFolder,
    manifest_path: Optional[Path] = None
) -> torch.FloatTensor:
    """
    Calculates normalized inverse-frequency class weights directly from the training data.
    
    Weights are mapped strictly to the ImageFolder `class_to_idx` index ordering
    and normalized so that sum(weights) equals the number of classes (5.0).
    
    Args:
        train_dataset: Loaded ImageFolder training dataset.
        manifest_path: Optional path to train_manifest.csv for verification.
        
    Returns:
        torch.FloatTensor of shape (num_classes,) containing normalized weights.
    """
    class_to_idx = train_dataset.class_to_idx
    num_classes = len(class_to_idx)
    
    # Count targets from ImageFolder samples
    counts = {idx: 0 for idx in class_to_idx.values()}
    for _, target in train_dataset.samples:
        counts[target] += 1
        
    # If manifest is supplied, verify counts match
    if manifest_path and Path(manifest_path).exists():
        df = pd.read_csv(manifest_path)
        manifest_counts = df['class_label'].value_counts().to_dict()
        for cls_name, idx in class_to_idx.items():
            if cls_name in manifest_counts and manifest_counts[cls_name] != counts[idx]:
                raise ValueError(
                    f"Count mismatch for class '{cls_name}': ImageFolder={counts[idx]}, Manifest={manifest_counts[cls_name]}"
                )

    total_samples = sum(counts.values())
    
    # Inverse frequency: total / count
    inv_freqs = [total_samples / counts[idx] for idx in range(num_classes)]
    sum_inv = sum(inv_freqs)
    
    # Normalize so sum(weights) == num_classes
    norm_weights = [(inv / sum_inv) * num_classes for inv in inv_freqs]
    
    return torch.FloatTensor(norm_weights)


def get_dataloaders(
    data_dir: Path = Path("data/processed"),
    batch_size: int = 32,
    num_workers: Optional[int] = None,
    pin_memory: bool = True
) -> Tuple[DataLoader, DataLoader, Optional[DataLoader], Dict[str, int], torch.FloatTensor]:
    """
    Constructs PyTorch DataLoaders for train and val splits (and optionally loads test if explicitly requested).
    
    Windows-safe DataLoader defaults:
    - On Windows, defaults to num_workers=0 to prevent multiprocessing spawning deadlocks,
      unless overridden.
    
    Args:
        data_dir: Path to root processed directory containing train/, val/, test/.
        batch_size: Mini-batch size (default 32, optimized for 6GB VRAM).
        num_workers: Number of DataLoader worker subprocesses.
        pin_memory: Whether to pin memory in CUDA page-locked allocation.
        
    Returns:
        Tuple of:
            - train_loader
            - val_loader
            - test_loader (None by default to enforce test set isolation)
            - class_to_idx dictionary
            - class_weights FloatTensor
    """
    data_dir = Path(data_dir)
    train_dir = data_dir / "train"
    val_dir = data_dir / "val"
    
    if not train_dir.exists() or not val_dir.exists():
        raise FileNotFoundError(f"Missing processed splits under '{data_dir}'. Ensure Phase 2A splitting has completed.")
        
    train_transform, eval_transform = get_transforms()
    
    train_dataset = datasets.ImageFolder(str(train_dir), transform=train_transform)
    val_dataset = datasets.ImageFolder(str(val_dir), transform=eval_transform)
    
    class_to_idx = train_dataset.class_to_idx
    
    # Automatic Windows-safe worker selection
    if num_workers is None:
        num_workers = 0 if os.name == 'nt' else 2
        
    # Pin memory only when CUDA is available
    use_pin = pin_memory and torch.cuda.is_available()
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=use_pin
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=use_pin
    )
    
    # Calculate exact dynamic class weights from the training set
    manifest_path = Path("data/manifests/train_manifest.csv")
    class_weights = calculate_class_weights(train_dataset, manifest_path=manifest_path)
    
    return train_loader, val_loader, None, class_to_idx, class_weights


def get_test_dataloader(
    data_dir: Path = Path("data/processed"),
    batch_size: int = 32,
    num_workers: Optional[int] = None
) -> Tuple[DataLoader, datasets.ImageFolder]:
    """
    Constructs the DataLoader strictly for final evaluation on the isolated test set.
    Must ONLY be called during final model evaluation.
    """
    test_dir = Path(data_dir) / "test"
    if not test_dir.exists():
        raise FileNotFoundError(f"Test split directory not found at {test_dir}")
        
    _, eval_transform = get_transforms()
    test_dataset = datasets.ImageFolder(str(test_dir), transform=eval_transform)
    
    if num_workers is None:
        num_workers = 0 if os.name == 'nt' else 2
        
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available()
    )
    
    return test_loader, test_dataset

