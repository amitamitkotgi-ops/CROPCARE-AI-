---
name: deep-learning
description: Responsible for PyTorch MobileNetV3 transfer learning, training pipeline, loss weighting, checkpoint management, deterministic model evaluation, and inference for CROPCARE AI.
---

# Deep Learning Skill — CROPCARE AI

## 1. Role and Responsibilities
The **Deep Learning** skill is responsible for the neural network training, evaluation, and inference architecture of CROPCARE AI. It focuses on fine-tuning **MobileNetV3** (Large or Small) for edge-efficient crop disease diagnosis, handling class imbalance, managing model weights, and ensuring scientifically rigorous, non-fabricated performance evaluation.

Key responsibilities:
- Implement transfer learning using torchvision's pretrained `mobilenet_v3_large` or `mobilenet_v3_small`.
- Design a custom classification head suited to target crop disease classes with dropout for regularization.
- Implement weighted cross-entropy or focal loss to combat disease class imbalances.
- Configure learning rate scheduling (Cosine Annealing with Warm Restarts or StepLR) and early stopping.
- Manage PyTorch state checkpoints (`best_model.pth` and `last_checkpoint.pth`) tracking validation metrics.
- Execute deterministic evaluation generating multi-class confusion matrices, per-class precision, recall, and macro F1 scores.
- Treat ONNX and TorchScript exports strictly as optional future optimizations, prioritizing clean PyTorch execution for the initial release.

---

## 2. When to Use This Skill
Activate this skill whenever:
- Designing or modifying the neural network architecture in PyTorch.
- Training baseline or production disease classification models.
- Tuning hyperparameters (learning rate, weight decay, batch size, loss weights).
- Evaluating model checkpoints against the held-out test split.
- Setting up the PyTorch model inference service consumed by the FastAPI backend.

---

## 3. Required Technical Knowledge
- **Framework**: PyTorch (`torch`, `torchvision`, `torch.nn`, `torch.optim`).
- **Architecture**: MobileNetV3 inverted residual blocks, depthwise separable convolutions, squeeze-and-excitation layers.
- **Training Techniques**: Transfer learning, layer freezing/unfreezing, gradient clipping, mixed-precision training (`torch.cuda.amp` where GPU available, with clean CPU fallback).
- **Metrics**: Scikit-learn classification reports (`precision_score`, `recall_score`, `f1_score`, `confusion_matrix`).
- **Reproducibility**: Global seed management across Python, NumPy, and PyTorch.

---

## 4. Step-by-Step Workflow

```
[Processed Dataset Manifest]
            │
            ▼
1. Model Instantiation (torchvision.models.mobilenet_v3_large(weights='DEFAULT'))
            │
            ▼
2. Custom Head Architecture (Linear -> BatchNorm/Dropout -> Linear(num_classes))
            │
            ▼
3. Loss & Optimizer Setup (Weighted CrossEntropyLoss, AdamW, CosineAnnealingLR)
            │
            ▼
4. Phased Training Loop
   ├── Phase A: Frozen backbone, train classifier head (3-5 epochs)
   └── Phase B: Unfreeze top blocks, fine-tune with reduced LR (10-20 epochs)
            │
            ▼
5. Validation & Checkpointing (Save best_model.pth based on validation Macro F1)
            │
            ▼
6. Deterministic Test Set Evaluation (Generate metrics.json & confusion_matrix.png)
```

### Detailed Execution Steps:
1. **Model Construction**:
   Load `torchvision.models.mobilenet_v3_large(weights=MobileNet_V3_Large_Weights.DEFAULT)`.
   Replace the default `classifier[3]` linear layer with `nn.Linear(in_features, num_classes)`.
2. **Loss Weighting**:
   Compute class weights as $w_c = \frac{N}{C \times N_c}$ where $N$ is total samples, $C$ is class count, and $N_c$ is class sample count. Pass `weight=torch.tensor(weights)` to `nn.CrossEntropyLoss()`.
3. **Phased Training**:
   Freeze backbone parameters initially (`param.requires_grad = False`). Train top head. Then unfreeze `features[13:]` and continue training with an order-of-magnitude lower learning rate.
4. **Validation Monitoring**:
   Evaluate on validation set after each epoch. Compute validation loss and macro F1 score. Save checkpoint when validation macro F1 reaches a new peak.
5. **Deterministic Testing**:
   Load `best_model.pth`. Run inference on the independent test split with `torch.no_grad()`. Log ground truth vs predicted labels. Output classification report.

---

## 5. Project-Specific Architecture Rules
- **Approved Backbone**: MobileNetV3 is the primary approved backbone for its high edge efficiency and lightweight parameter footprint.
- **Forbidden Frameworks**: No heavy multi-model ensembles, no server-scale transformers (e.g., ViT-Huge) that prevent local execution, no unapproved third-party training wrappers (no Lightning unless explicitly decided; keep standard PyTorch).
- **Optimization Status**: Standard PyTorch state dictionary checkpointing (`.pth`) is the mandatory format. ONNX and TorchScript exports are optional post-MVP optimizations.
- **Checkpoint Safety**: Never store checkpoints exceeding 50 MB in Git. Use `.gitignore` for `*.pth` and manage local storage in `models/checkpoints/`.

---

## 6. Input and Output Expectations
- **Inputs**:
  - `data/processed/` directory with train/val/test splits or `dataset_manifest.json`.
  - `class_to_idx.json` dictionary mapping class strings to integers.
- **Outputs**:
  - `models/checkpoints/best_model.pth`: PyTorch state dictionary containing model weights, epoch, and metric scores.
  - `models/checkpoints/model_config.json`: Metadata with architecture name, input dimensions ($224 \times 224$), mean/std normalization values, and class labels.
  - `reports/evaluation/test_metrics.json`: Unbiased performance metrics on the test split.

---

## 7. Quality Checklist
- [ ] Reproducibility seed is explicitly set (`torch.manual_seed(42)`, `np.random.seed(42)`).
- [ ] Model architecture matches MobileNetV3 specification with correct class count.
- [ ] Image normalization uses standard ImageNet parameters: `mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`.
- [ ] Best checkpoint selection is governed by Validation Macro F1, not training loss.
- [ ] Real evaluation metrics are recorded—zero fabricated numbers.
- [ ] Both CPU and CUDA execution modes operate seamlessly without hardcoded `.cuda()` calls.

---

## 8. Common Mistakes to Avoid
- **Evaluating on Train or Val Split**: Reporting test accuracy computed on the validation or training set causes severe reporting bias.
- **Missing `model.eval()`**: Forgetting to toggle `model.eval()` before evaluation causes dropout and batch normalization to operate in training mode.
- **Hardcoded CUDA Calls**: Using `x.cuda()` instead of `x.to(device)` crashes execution on CPU-only machines (Windows 11 without dedicated GPU).
- **Ignoring Low-Confidence Outputs**: Blindly outputting the `argmax` prediction even when maximum softmax probability is below 0.40 without an "Uncertain / Low Confidence" threshold.

---

## 9. Testing and Validation Requirements
- Unit test model instantiation: feed a random tensor `torch.randn(1, 3, 224, 224)` and verify output shape is `(1, num_classes)`.
- Test checkpoint saving and loading: assert that reloaded weights produce identical outputs up to numerical precision ($1\times 10^{-6}$).
- Verify loss computation does not produce `NaN` or infinite gradients during the first batch.

---

## 10. Collaboration and Handoff Requirements
- **Handoff to Computer Vision Specialist**: Provide the specific convolutional layer name (`features[-1]`) for Grad-CAM activation hooking.
- **Handoff to Backend Engineer**: Deliver `best_model.pth`, `model_config.json`, and a standalone `InferencePipeline` class for integration into FastAPI.

