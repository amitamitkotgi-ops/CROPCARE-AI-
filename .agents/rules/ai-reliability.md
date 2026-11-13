---
description: "Enforces scientific integrity, non-fabrication of metrics, uncertainty handling, explainability boundaries, and verification gates for CROPCARE AI."
---

# AI Reliability & Scientific Integrity Rule — CROPCARE AI

## 1. Zero Fabrication Policy
- **No Fabricated Outputs**: Developers and agents must NEVER invent, simulate, or hardcode fake model predictions, test set accuracies, confusion matrices, or benchmark numbers.
- **Genuine Benchmarks**: All reported metrics (F1 score, precision, recall) must derive from actual deterministic execution against documented, held-out test datasets.
- **Honest Test Runs**: If an evaluation fails or an accuracy metric is poor, document the real result and formulate an engineering remedy. Never fabricate a passing score.

## 2. Condition vs. Severity Grading
- **Healthy is a Distinct Condition**: A healthy plant has condition `Healthy` and has NO severity tier. Never classify a healthy plant as "Low Severity (0%)".
- **Severity Tiers**: Severity grading applies exclusively to diseased specimens, structured as:
  - **Low Severity**: Lesion area $< 10\%$
  - **Medium Severity**: Lesion area $10\%\text{--}30\%$
  - **High Severity**: Lesion area $> 30\%$
- **Provisional Prototype Status**: All documentation, APIs, and UI elements must explicitly disclose that the $10\%$ and $30\%$ thresholds are **provisional, configurable prototype values** designed to be calibrated per crop and pathogen type, NOT universally validated botanical constants.

## 3. Explainability vs. Segmentation Separation
- **Grad-CAM Is NOT Segmentation**: Grad-CAM heatmaps highlight coarse neural network feature activation (where the model "looked"). They do not delineate physical lesion boundaries.
- **Strict Visual Labeling**: Grad-CAM outputs must be labeled "Model Attention Map". Physical lesion boundaries must be labeled "Lesion Mask" and generated via contour or segmentation algorithms.

## 4. Environmental Risk vs. Confirmed Infection Separation
- **Favorability Is NOT Infection**: High environmental disease favorability (e.g., $95\%$ humidity and $20^\circ\text{C}$ temperature) indicates conditions conducive to spore germination; it does NOT mean the plant is infected.
- **Distinct Reporting**: Environmental risk indices and visual leaf diagnoses must remain distinct data channels. Never report an environmental risk index as a visual diagnosis.

## 5. Longitudinal Progression Integrity & Uncertainty
- **Same Registered Plant Mandate**: Progression tracking is only scientifically valid across multi-temporal images of the **identical registered plant specimen** (`plant_id`). Never compute progression deltas across different plants.
- **Capture Condition Validation**: Prior to calculating progression deltas ($\Delta S / \Delta t$), validate image comparability across sharpness, illumination/exposure, and perspective angle.
- **Mandatory Uncertainty Disclosure**: When capture conditions differ substantially (e.g., severe lighting shift, high blur, extreme angle change), the system must **explicitly report uncertainty** and classify the progression state as `Indeterminate`, rather than producing a deceptive progression trajectory.

## 6. Human-in-the-Loop Verification for Retraining
- **No Automatic Retraining on Unverified Data**: Never feed unverified user uploads or unconfirmed AI predictions back into the model training pipeline.
- **Expert Gate**: Only records that have been reviewed, verified, and stamped by a qualified human expert agronomist in the `expert_feedback` table may be exported for future model retraining.

## 7. Factual Agricultural Knowledge Grounding
- **Verified Sources Only**: All agronomic disease profiles, symptom lists, and management advice must cite authoritative institutions (ICAR, State Agricultural Universities, FAO, or peer-reviewed literature).
- **No Hallucinated Agrochemicals**: The LLM + RAG system must never generate advice recommending unverified folk mixtures, banned chemicals, or speculative dosages.

