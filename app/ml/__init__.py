"""
CROPCARE AI - Machine Learning & Diagnostic Package
Exports dataset utilities, MobileNetV3-Small model builders, training engine, and evaluators.
"""

from app.ml.dataset import (
    get_transforms,
    calculate_class_weights,
    get_dataloaders,
    get_test_dataloader,
    IMAGE_SIZE,
    IMAGENET_MEAN,
    IMAGENET_STD
)
from app.ml.model import (
    build_mobilenet_v3_small,
    set_backbone_trainable,
    count_parameters,
    save_checkpoint,
    load_checkpoint
)
from app.ml.train import run_training, set_seed
from app.ml.evaluate import evaluate_model, run_test_evaluation
from app.ml.gradcam import (
    GradCAM,
    overlay_heatmap,
    explain_image,
    save_gradcam_visualization
)
from app.ml.severity import (
    SeverityConfig,
    extract_leaf_mask,
    extract_lesion_mask,
    calculate_disease_severity,
    create_severity_overlay,
    save_severity_analysis_figure
)
from app.ml.progression import (
    ProgressionConfig,
    compute_laplacian_variance,
    compute_lab_histogram,
    compute_histogram_correlation,
    compute_leaf_geometry,
    evaluate_capture_comparability,
    evaluate_progression_trajectory,
    save_standardized_leaf_image
)

__all__ = [
    "get_transforms",
    "calculate_class_weights",
    "get_dataloaders",
    "get_test_dataloader",
    "IMAGE_SIZE",
    "IMAGENET_MEAN",
    "IMAGENET_STD",
    "build_mobilenet_v3_small",
    "set_backbone_trainable",
    "count_parameters",
    "save_checkpoint",
    "load_checkpoint",
    "run_training",
    "set_seed",
    "evaluate_model",
    "run_test_evaluation",
    "GradCAM",
    "overlay_heatmap",
    "explain_image",
    "save_gradcam_visualization",
    "SeverityConfig",
    "extract_leaf_mask",
    "extract_lesion_mask",
    "calculate_disease_severity",
    "create_severity_overlay",
    "save_severity_analysis_figure",
    "ProgressionConfig",
    "compute_laplacian_variance",
    "compute_lab_histogram",
    "compute_histogram_correlation",
    "compute_leaf_geometry",
    "evaluate_capture_comparability",
    "evaluate_progression_trajectory",
    "save_standardized_leaf_image"
]
