"""
CROPCARE AI - Two-Stage Training Engine for MobileNetV3-Small
Module: app.ml.train

Implements:
- Stage 1: Frozen backbone classifier warmup.
- Stage 2: End-to-end fine-tuning with Cosine Annealing learning rate.
- Automatic Mixed Precision (AMP), GPU memory tracking, and early stopping.
- Checkpoint persistence and training history recording.
"""

import os
import sys
import time
import json
import random
import argparse
from pathlib import Path

# Ensure project root is in sys.path when invoked directly as a script
project_root = Path(__file__).resolve().parent.parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from typing import Dict, Any, Tuple, List, Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, f1_score

from app.ml.dataset import get_dataloaders
from app.ml.model import (
    build_mobilenet_v3_small,
    set_backbone_trainable,
    count_parameters,
    save_checkpoint
)


def set_seed(seed: int = 42) -> None:
    """
    Enforces deterministic reproducibility across random, numpy, and torch.
    Note: Certain CUDA operations (like atomic adds in backward passes) may retain slight
    non-determinism; deterministic flags are enabled to maximize repeatability.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: Optional[torch.amp.GradScaler],
    device: torch.device
) -> Tuple[float, float, float]:
    """
    Executes one training epoch across the DataLoader with AMP if available.
    Returns: (epoch_loss, epoch_accuracy, epoch_macro_f1)
    """
    model.train()
    running_loss = 0.0
    all_preds: List[int] = []
    all_targets: List[int] = []
    use_cuda = device.type == 'cuda'

    for images, targets in loader:
        images = images.to(device, non_blocking=use_cuda)
        targets = targets.to(device, non_blocking=use_cuda)

        optimizer.zero_grad()

        if scaler is not None and use_cuda:
            with torch.amp.autocast('cuda'):
                outputs = model(images)
                loss = criterion(outputs, targets)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            outputs = model(images)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()

        running_loss += loss.item() * images.size(0)
        preds = torch.argmax(outputs, dim=1).detach().cpu().numpy()
        all_preds.extend(preds)
        all_targets.extend(targets.detach().cpu().numpy())

    epoch_loss = running_loss / len(loader.dataset)
    epoch_acc = float(accuracy_score(all_targets, all_preds))
    epoch_f1 = float(f1_score(all_targets, all_preds, average='macro', zero_division=0))

    return epoch_loss, epoch_acc, epoch_f1


def validate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device
) -> Tuple[float, float, float]:
    """
    Evaluates the model across the validation partition.
    Returns: (val_loss, val_accuracy, val_macro_f1)
    """
    model.eval()
    running_loss = 0.0
    all_preds: List[int] = []
    all_targets: List[int] = []
    use_cuda = device.type == 'cuda'

    with torch.no_grad():
        for images, targets in loader:
            images = images.to(device, non_blocking=use_cuda)
            targets = targets.to(device, non_blocking=use_cuda)

            if use_cuda:
                with torch.amp.autocast('cuda'):
                    outputs = model(images)
                    loss = criterion(outputs, targets)
            else:
                outputs = model(images)
                loss = criterion(outputs, targets)

            running_loss += loss.item() * images.size(0)
            preds = torch.argmax(outputs, dim=1).detach().cpu().numpy()
            all_preds.extend(preds)
            all_targets.extend(targets.detach().cpu().numpy())

    val_loss = running_loss / len(loader.dataset)
    val_acc = float(accuracy_score(all_targets, all_preds))
    val_f1 = float(f1_score(all_targets, all_preds, average='macro', zero_division=0))

    return val_loss, val_acc, val_f1


def run_training(
    data_dir: Path = Path("data/processed"),
    output_dir: Path = Path("models"),
    batch_size: int = 32,
    epochs_stage1: int = 5,
    epochs_stage2: int = 10,
    lr_stage1: float = 1e-3,
    lr_stage2: float = 1e-4,
    weight_decay: float = 1e-2,
    patience: int = 4,
    seed: int = 42,
    num_workers: Optional[int] = None
) -> Dict[str, Any]:
    """
    Executes the two-stage training workflow:
    - Stage 1: Train classifier head (backbone frozen).
    - Stage 2: Fine-tune entire network with Cosine Annealing.
    """
    set_seed(seed)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[CROPCARE AI] Execution device: {device}")
    if device.type == "cuda":
        print(f"[CROPCARE AI] GPU: {torch.cuda.get_device_name(0)}")
        print(f"[CROPCARE AI] Initial VRAM Allocated: {torch.cuda.memory_allocated() / 1024**2:.2f} MB")

    # Load DataLoaders (Test set is strictly excluded)
    train_loader, val_loader, _, class_to_idx, class_weights = get_dataloaders(
        data_dir=data_dir,
        batch_size=batch_size,
        num_workers=num_workers
    )

    print(f"[CROPCARE AI] Classes: {list(class_to_idx.keys())}")
    print(f"[CROPCARE AI] Dynamically computed class weights (sum={class_weights.sum().item():.2f}):")
    for cls_name, idx in class_to_idx.items():
        print(f"  - {cls_name} (idx {idx}): weight = {class_weights[idx].item():.4f}")

    criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))

    # Initialize model
    model = build_mobilenet_v3_small(
        num_classes=len(class_to_idx),
        pretrained=True,
        freeze_backbone=True
    ).to(device)

    trainable_p, total_p = count_parameters(model)
    print(f"[CROPCARE AI] Stage 1 Initialized: {trainable_p:,} trainable / {total_p:,} total parameters")

    scaler = torch.amp.GradScaler('cuda') if device.type == "cuda" else None

    history = {
        'config': {
            'seed': seed,
            'batch_size': batch_size,
            'epochs_stage1': epochs_stage1,
            'epochs_stage2': epochs_stage2,
            'lr_stage1': lr_stage1,
            'lr_stage2': lr_stage2,
            'weight_decay': weight_decay,
            'class_to_idx': class_to_idx,
            'class_weights': class_weights.tolist(),
            'device': str(device),
            'torch_version': torch.__version__
        },
        'epochs': []
    }

    best_val_loss = float("inf")
    best_epoch = -1
    patience_counter = 0

    total_epochs = epochs_stage1 + epochs_stage2

    # ------------------ STAGE 1: WARMUP HEAD ------------------
    if epochs_stage1 > 0:
        print(f"\n=== Starting Stage 1: Training Classifier Head ({epochs_stage1} epochs) ===")
        optimizer_s1 = torch.optim.AdamW(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=lr_stage1,
            weight_decay=weight_decay
        )

        for epoch in range(1, epochs_stage1 + 1):
            t0 = time.time()
            train_loss, train_acc, train_f1 = train_one_epoch(
                model, train_loader, criterion, optimizer_s1, scaler, device
            )
            val_loss, val_acc, val_f1 = validate(model, val_loader, criterion, device)
            elapsed = time.time() - t0

            vram_peak = torch.cuda.max_memory_allocated() / 1024**2 if device.type == "cuda" else 0.0

            epoch_record = {
                'epoch': epoch,
                'stage': 1,
                'train_loss': round(train_loss, 4),
                'train_acc': round(train_acc, 4),
                'train_macro_f1': round(train_f1, 4),
                'val_loss': round(val_loss, 4),
                'val_acc': round(val_acc, 4),
                'val_macro_f1': round(val_f1, 4),
                'lr': lr_stage1,
                'vram_peak_mb': round(vram_peak, 2),
                'time_sec': round(elapsed, 2)
            }
            history['epochs'].append(epoch_record)

            print(
                f"Epoch {epoch:2d}/{total_epochs} [Stage 1] | "
                f"Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} | "
                f"Val Loss: {val_loss:.4f} Acc: {val_acc:.4f} F1: {val_f1:.4f} | "
                f"Peak VRAM: {vram_peak:.0f}MB ({elapsed:.1f}s)"
            )

            # Checkpoint best model
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_epoch = epoch
                patience_counter = 0
                save_checkpoint(
                    output_dir / "best_model.pth",
                    model=model,
                    optimizer=optimizer_s1,
                    epoch=epoch,
                    metrics={'val_loss': val_loss, 'val_acc': val_acc, 'val_f1': val_f1},
                    class_to_idx=class_to_idx,
                    extra_meta={'stage': 1, 'seed': seed}
                )

    # ------------------ STAGE 2: END-TO-END FINE-TUNING ------------------
    if epochs_stage2 > 0:
        print(f"\n=== Starting Stage 2: Fine-Tuning Full Network ({epochs_stage2} epochs) ===")
        set_backbone_trainable(model, trainable=True)
        trainable_p, total_p = count_parameters(model)
        print(f"[CROPCARE AI] Stage 2 Initialized: {trainable_p:,} trainable / {total_p:,} total parameters")

        # Differential learning rate: lower for backbone, higher for head
        optimizer_s2 = torch.optim.AdamW([
            {'params': model.features.parameters(), 'lr': lr_stage2},
            {'params': model.classifier.parameters(), 'lr': lr_stage2 * 5}
        ], weight_decay=weight_decay)

        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer_s2,
            T_max=epochs_stage2,
            eta_min=1e-6
        )

        for s2_epoch in range(1, epochs_stage2 + 1):
            epoch = epochs_stage1 + s2_epoch
            t0 = time.time()

            train_loss, train_acc, train_f1 = train_one_epoch(
                model, train_loader, criterion, optimizer_s2, scaler, device
            )
            val_loss, val_acc, val_f1 = validate(model, val_loader, criterion, device)
            scheduler.step()
            elapsed = time.time() - t0

            vram_peak = torch.cuda.max_memory_allocated() / 1024**2 if device.type == "cuda" else 0.0
            current_lr = scheduler.get_last_lr()[0]

            epoch_record = {
                'epoch': epoch,
                'stage': 2,
                'train_loss': round(train_loss, 4),
                'train_acc': round(train_acc, 4),
                'train_macro_f1': round(train_f1, 4),
                'val_loss': round(val_loss, 4),
                'val_acc': round(val_acc, 4),
                'val_macro_f1': round(val_f1, 4),
                'lr': current_lr,
                'vram_peak_mb': round(vram_peak, 2),
                'time_sec': round(elapsed, 2)
            }
            history['epochs'].append(epoch_record)

            print(
                f"Epoch {epoch:2d}/{total_epochs} [Stage 2] | "
                f"Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} | "
                f"Val Loss: {val_loss:.4f} Acc: {val_acc:.4f} F1: {val_f1:.4f} | "
                f"LR: {current_lr:.1e} Peak VRAM: {vram_peak:.0f}MB ({elapsed:.1f}s)"
            )

            # Checkpoint best model
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_epoch = epoch
                patience_counter = 0
                save_checkpoint(
                    output_dir / "best_model.pth",
                    model=model,
                    optimizer=optimizer_s2,
                    scheduler=scheduler,
                    epoch=epoch,
                    metrics={'val_loss': val_loss, 'val_acc': val_acc, 'val_f1': val_f1},
                    class_to_idx=class_to_idx,
                    extra_meta={'stage': 2, 'seed': seed}
                )
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    print(f"\n[CROPCARE AI] Early stopping triggered after {patience} epochs without validation improvement.")
                    break

    # Save last model state
    save_checkpoint(
        output_dir / "last_model.pth",
        model=model,
        epoch=len(history['epochs']),
        class_to_idx=class_to_idx,
        extra_meta={'best_epoch': best_epoch, 'best_val_loss': best_val_loss}
    )

    # Persist training history
    history_file = output_dir / "training_history.json"
    with open(history_file, 'w', encoding='utf-8') as f:
        json.dump(history, f, indent=2)

    print(f"\n[CROPCARE AI] Training Complete! Best epoch: {best_epoch} (Val Loss: {best_val_loss:.4f})")
    print(f"[CROPCARE AI] Saved best model to: {output_dir / 'best_model.pth'}")
    print(f"[CROPCARE AI] Saved training history to: {history_file}")

    return history


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="CROPCARE AI - Train MobileNetV3-Small")
    parser.add_argument("--epochs-stage1", type=int, default=5, help="Stage 1 warmup epochs")
    parser.add_argument("--epochs-stage2", type=int, default=10, help="Stage 2 fine-tuning epochs")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size (default 32 for 6GB VRAM)")
    parser.add_argument("--lr-stage1", type=float, default=1e-3, help="Stage 1 learning rate")
    parser.add_argument("--lr-stage2", type=float, default=1e-4, help="Stage 2 learning rate")
    parser.add_argument("--patience", type=int, default=4, help="Early stopping patience")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    parser.add_argument("--num-workers", type=int, default=None, help="DataLoader workers (default 0 for Windows)")

    args = parser.parse_args()

    run_training(
        epochs_stage1=args.epochs_stage1,
        epochs_stage2=args.epochs_stage2,
        batch_size=args.batch_size,
        lr_stage1=args.lr_stage1,
        lr_stage2=args.lr_stage2,
        patience=args.patience,
        seed=args.seed,
        num_workers=args.num_workers
    )
