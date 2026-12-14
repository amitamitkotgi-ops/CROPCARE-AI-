"""
CROPCARE AI - Standalone Evaluation Engine & Metric Reporting
Module: app.ml.evaluate

Calculates comprehensive classification metrics on the isolated test set:
- Accuracy, Precision, Recall, Macro F1, Weighted F1
- Per-class classification reports (CSV and JSON)
- 5x5 raw and normalized confusion matrices (CSV and PNG)
- Misclassified samples log (CSV)
- Persists metrics to models/metrics/
"""

import os
import sys
import time
import json
import argparse
from pathlib import Path

# Ensure project root is in sys.path when invoked directly as a script
project_root = Path(__file__).resolve().parent.parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from typing import Dict, Any, Tuple, List

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix
)

# Set non-interactive matplotlib backend
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from app.ml.dataset import get_test_dataloader
from app.ml.model import load_checkpoint


def evaluate_model(
    model: nn.Module,
    loader: DataLoader,
    test_dataset: datasets.ImageFolder,
    class_names: List[str],
    device: torch.device
) -> Tuple[Dict[str, Any], pd.DataFrame, pd.DataFrame]:
    """
    Executes inference over a DataLoader in inference_mode and computes full classification metrics.
    Returns:
        - results dict
        - per_class_df (DataFrame)
        - misclassified_df (DataFrame)
    """
    model.eval()
    all_preds: List[int] = []
    all_targets: List[int] = []
    all_probs: List[np.ndarray] = []

    use_cuda = device.type == 'cuda'

    start_eval_time = time.time()

    with torch.inference_mode():
        for images, targets in loader:
            images = images.to(device, non_blocking=use_cuda)
            outputs = model(images)
            probs = torch.softmax(outputs, dim=1).cpu().numpy()
            preds = np.argmax(probs, axis=1)

            all_preds.extend(preds.tolist())
            all_targets.extend(targets.numpy().tolist())
            all_probs.extend(probs)

    eval_duration = time.time() - start_eval_time

    y_true = np.array(all_targets)
    y_pred = np.array(all_preds)

    # 1. Overall Accuracy
    accuracy = float(accuracy_score(y_true, y_pred))

    # 2. Macro & Weighted Metrics
    p_macro, r_macro, f1_macro, _ = precision_recall_fscore_support(y_true, y_pred, average='macro', zero_division=0)
    p_weighted, r_weighted, f1_weighted, _ = precision_recall_fscore_support(y_true, y_pred, average='weighted', zero_division=0)

    # 3. Per-class report
    clf_report_dict = classification_report(
        y_true,
        y_pred,
        target_names=class_names,
        output_dict=True,
        zero_division=0
    )
    clf_report_text = classification_report(
        y_true,
        y_pred,
        target_names=class_names,
        zero_division=0
    )

    # Build per-class DataFrame
    per_class_rows = []
    for cname in class_names:
        stats = clf_report_dict[cname]
        per_class_rows.append({
            'class_name': cname,
            'precision': round(float(stats['precision']), 4),
            'recall': round(float(stats['recall']), 4),
            'f1_score': round(float(stats['f1-score']), 4),
            'support': int(stats['support'])
        })
    per_class_df = pd.DataFrame(per_class_rows)

    # 4. Confusion Matrix (Raw and Normalized)
    cm_raw = confusion_matrix(y_true, y_pred)
    cm_norm = confusion_matrix(y_true, y_pred, normalize='true')

    # 5. Misclassified samples analysis
    misclassified_records = []
    for idx, (true_idx, pred_idx) in enumerate(zip(y_true, y_pred)):
        if true_idx != pred_idx:
            sample_path = test_dataset.samples[idx][0]
            # Convert to relative path from project root if feasible
            try:
                rel_path = str(Path(sample_path).relative_to(project_root)).replace('\\', '/')
            except Exception:
                rel_path = str(sample_path).replace('\\', '/')

            pred_prob = float(all_probs[idx][pred_idx])
            true_prob = float(all_probs[idx][true_idx])

            misclassified_records.append({
                'image_path': rel_path,
                'true_class_idx': int(true_idx),
                'true_class_label': class_names[true_idx],
                'predicted_class_idx': int(pred_idx),
                'predicted_class_label': class_names[pred_idx],
                'confidence': round(pred_prob, 4),
                'true_class_probability': round(true_prob, 4)
            })
    misclassified_df = pd.DataFrame(misclassified_records)

    results = {
        'total_samples': len(y_true),
        'evaluation_duration_seconds': round(eval_duration, 3),
        'accuracy': round(accuracy, 6),
        'macro_metrics': {
            'precision': round(float(p_macro), 6),
            'recall': round(float(r_macro), 6),
            'f1_score': round(float(f1_macro), 6)
        },
        'weighted_metrics': {
            'precision': round(float(p_weighted), 6),
            'recall': round(float(r_weighted), 6),
            'f1_score': round(float(f1_weighted), 6)
        },
        'per_class_report': clf_report_dict,
        'classification_report_text': clf_report_text,
        'confusion_matrix_raw': cm_raw.tolist(),
        'confusion_matrix_normalized': np.round(cm_norm, 6).tolist(),
        'total_misclassified': len(misclassified_records),
        'class_names': class_names
    }

    return results, per_class_df, misclassified_df


def save_confusion_matrix_plot(
    cm_raw: np.ndarray,
    class_names: List[str],
    output_path: Path
) -> None:
    """
    Renders and saves a high-resolution, clearly labelled confusion matrix graphic.
    """
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(cm_raw, interpolation='nearest', cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)

    # Format short labels for readability
    short_labels = [c.replace("tomato_", "").replace("_", " ").title() for c in class_names]

    ax.set(
        xticks=np.arange(cm_raw.shape[1]),
        yticks=np.arange(cm_raw.shape[0]),
        xticklabels=short_labels,
        yticklabels=short_labels,
        title=f"MobileNetV3-Small Test Set Confusion Matrix (N = {cm_raw.sum()})",
        ylabel='True Label',
        xlabel='Predicted Label'
    )

    plt.setp(ax.get_xticklabels(), rotation=35, ha="right", rotation_mode="anchor")

    # Annotate counts inside matrix cells
    thresh = cm_raw.max() / 2.
    for i in range(cm_raw.shape[0]):
        for j in range(cm_raw.shape[1]):
            ax.text(
                j, i, format(cm_raw[i, j], 'd'),
                ha="center", va="center",
                color="white" if cm_raw[i, j] > thresh else "black",
                fontweight='bold'
            )

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close(fig)


def run_test_evaluation(
    model_path: Path = Path("models/best_model.pth"),
    data_dir: Path = Path("data/processed"),
    output_dir: Path = Path("models/metrics"),
    batch_size: int = 32
) -> Dict[str, Any]:
    """
    Loads best_model.pth and runs evaluation strictly on the isolated test set.
    """
    model_path = Path(model_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if not model_path.exists():
        raise FileNotFoundError(f"Model checkpoint not found at '{model_path}'. Ensure model training has been completed.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[CROPCARE AI Evaluator] Using device: {device}")

    # Load model and checkpoint metadata
    model, checkpoint = load_checkpoint(model_path, device=device)
    saved_class_to_idx = checkpoint.get('class_to_idx', {})
    class_names = [k for k, v in sorted(saved_class_to_idx.items(), key=lambda item: item[1])]

    print(f"[CROPCARE AI Evaluator] Loaded checkpoint from epoch {checkpoint.get('epoch', 'N/A')}")
    print(f"[CROPCARE AI Evaluator] Target classes: {class_names}")

    # Load test DataLoader
    test_loader, test_dataset = get_test_dataloader(data_dir=data_dir, batch_size=batch_size, num_workers=0)
    print(f"[CROPCARE AI Evaluator] Loaded {len(test_dataset)} held-out test images.")

    # 1. Integrity check: test dataset count
    if len(test_dataset) != 1258:
        raise ValueError(f"Integrity check failed: Expected 1258 test images, got {len(test_dataset)}")

    # 2. Integrity check: class_to_idx alignment
    if saved_class_to_idx != test_dataset.class_to_idx:
        raise ValueError(
            f"Integrity check failed: Checkpoint class mapping {saved_class_to_idx} "
            f"does not match test dataset mapping {test_dataset.class_to_idx}"
        )

    print(f"[CROPCARE AI Evaluator] Pre-evaluation verification passed: class mapping & sample count valid.")

    results, per_class_df, misclassified_df = evaluate_model(
        model=model,
        loader=test_loader,
        test_dataset=test_dataset,
        class_names=class_names,
        device=device
    )

    # Attach checkpoint metadata
    results['checkpoint_epoch'] = checkpoint.get('epoch', None)
    results['checkpoint_stage'] = checkpoint.get('extra_meta', {}).get('stage', None)
    results['device'] = str(device)

    # 1. Persist JSON metrics
    metrics_path = output_dir / "test_metrics.json"
    with open(metrics_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2)

    # 2. Persist Confusion Matrix CSV
    cm_df = pd.DataFrame(
        results['confusion_matrix_raw'],
        index=[f"True_{c}" for c in class_names],
        columns=[f"Pred_{c}" for c in class_names]
    )
    cm_csv_path = output_dir / "confusion_matrix.csv"
    cm_df.to_csv(cm_csv_path)

    # 3. Persist Per-Class Metrics CSV
    per_class_csv_path = output_dir / "per_class_metrics.csv"
    per_class_df.to_csv(per_class_csv_path, index=False)

    # 4. Persist Misclassified Samples CSV
    misclassified_csv_path = output_dir / "misclassified_samples.csv"
    misclassified_df.to_csv(misclassified_csv_path, index=False)

    # 5. Persist Confusion Matrix Image
    cm_plot_path = output_dir / "confusion_matrix.png"
    save_confusion_matrix_plot(
        cm_raw=np.array(results['confusion_matrix_raw']),
        class_names=class_names,
        output_path=cm_plot_path
    )

    print("\n" + "="*55)
    print("        FINAL TEST SET EVALUATION REPORT        ")
    print("="*55)
    print(results['classification_report_text'])
    print(f"Total Samples Evaluated: {results['total_samples']}")
    print(f"Overall Accuracy       : {results['accuracy'] * 100:.2f}%")
    print(f"Macro F1 Score         : {results['macro_metrics']['f1_score'] * 100:.2f}%")
    print(f"Weighted F1 Score      : {results['weighted_metrics']['f1_score'] * 100:.2f}%")
    print(f"Misclassified Count    : {results['total_misclassified']} / {results['total_samples']}")
    print(f"Evaluation Duration    : {results['evaluation_duration_seconds']:.2f} seconds")
    print("="*55)
    print(f"Artifacts generated:")
    print(f"  - {metrics_path}")
    print(f"  - {cm_csv_path}")
    print(f"  - {per_class_csv_path}")
    print(f"  - {misclassified_csv_path}")
    print(f"  - {cm_plot_path}")

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="CROPCARE AI - Evaluate MobileNetV3-Small on Test Set")
    parser.add_argument("--model-path", type=str, default="models/best_model.pth", help="Path to checkpoint")
    parser.add_argument("--data-dir", type=str, default="data/processed", help="Path to data/processed")
    parser.add_argument("--output-dir", type=str, default="models/metrics", help="Directory for output metrics")
    parser.add_argument("--batch-size", type=int, default=32, help="Inference batch size")

    args = parser.parse_args()

    run_test_evaluation(
        model_path=Path(args.model_path),
        data_dir=Path(args.data_dir),
        output_dir=Path(args.output_dir),
        batch_size=args.batch_size
    )


