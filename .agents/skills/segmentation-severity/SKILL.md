---
name: segmentation-severity
description: Responsible for leaf and lesion area segmentation, surface area ratio calculation, and provisional severity classification (Low, Medium, High) with Healthy as a separate condition for CROPCARE AI.
---

# Segmentation & Severity Skill — CROPCARE AI

## 1. Role and Responsibilities
The **Segmentation & Severity** skill calculates the quantitative degree of pathological damage on plant foliage. It isolates the leaf surface from the background, segments visible necrotic/chlorotic lesions, computes the lesion-to-leaf surface area ratio, and assigns a calibrated severity grade.

Key responsibilities:
- Maintain strict conceptual separation between plant condition (**Healthy** vs. **Diseased**):
  - **Healthy**: Condition of the plant; leaves exhibit no significant necrotic or chlorotic lesions.
  - **Diseased**: Condition exhibiting symptoms, requiring severity estimation.
- Estimate the total leaf surface area in pixels ($A_{\text{leaf}}$) and total lesion area in pixels ($A_{\text{lesion}}$).
- Calculate the infection ratio:
  $$S = \frac{A_{\text{lesion}}}{A_{\text{leaf}}} \times 100\%$$
- Map ratio $S$ to **provisional, configurable prototype severity tiers**:
  - **Low Severity**: $S < 10\%$
  - **Medium Severity**: $10\% \le S \le 30\%$
  - **High Severity**: $S > 30\%$
- Explicitly state and document in all outputs and UI that these thresholds are **provisional prototype values** subject to agronomic calibration per crop and disease type, not universal botanical constants.

---

## 2. When to Use This Skill
Activate this skill whenever:
- Measuring disease severity on a confirmed diseased leaf image.
- Developing or tuning leaf and lesion segmentation pipelines (color-thresholding, contour analysis, or lightweight U-Net).
- Formulating treatment urgency recommendations based on measured leaf damage.
- Calibrating prototype severity thresholds for specific crops (e.g., Tomato Early Blight vs. Apple Scab).

---

## 3. Required Technical Knowledge
- **Image Segmentation Techniques**:
  - Baseline/Fast: OpenCV HSV/LAB color thresholding + morphological operations + contour extraction.
  - Advanced/Neural: Lightweight U-Net with MobileNet or ResNet-18 backbone (if computational budget permits).
- **Morphological Operations**: Dilation, erosion, opening (to remove background noise), closing (to bridge intra-lesion gaps).
- **Geometric Metrics**: Contour area computation (`cv2.contourArea`), convex hull, pixel masking.
- **Biostatistics**: Calibration of visual damage ratios against standardized agronomic disease assessment keys.

---

## 4. Step-by-Step Workflow

```
[Input Image + Predicted Condition]
                 │
                 ▼
1. Condition Check ──► If "Healthy" ──► [Return Severity: N/A, Condition: Healthy]
                 │
                 ▼ (If Diseased)
2. Leaf Mask Extraction (HSV green/yellow channel isolation + Otsu thresholding)
                 │
                 ▼
3. Lesion Mask Extraction (Necrotic brown/black/yellow spotting isolation)
                 │
                 ▼
4. Pixel Area Calculation (A_leaf = sum(leaf_mask), A_lesion = sum(lesion_mask))
                 │
                 ▼
5. Severity Ratio Computation (S = (A_lesion / A_leaf) * 100%)
                 │
                 ▼
6. Threshold Mapping (Low: <10%, Medium: 10-30%, High: >30%) [Configurable]
```

### Detailed Execution Steps:
1. **Pre-condition Gate**: If the MobileNetV3 classifier predicts `Healthy` with high confidence ($\ge 0.85$), bypass lesion segmentation. Return `condition = "Healthy"` and `severity = None`.
2. **Leaf Boundary Segmentation**:
   - Convert image to HSV color space.
   - Define broad botanical mask for foliage (green hues, yellowing foliage): $H \in [25, 95]$, $S \in [30, 255]$, $V \in [30, 255]$.
   - Apply morphological closing to fill interior leaf holes. Find external contours and select the primary leaf region $M_{\text{leaf}}$.
3. **Lesion Segmentation**:
   - Mask the original image with $M_{\text{leaf}}$ to exclude soil, shadows, and background.
   - In the LAB color space, necrotic brown and chlorotic yellow lesions exhibit distinct deviations in $a^*$ (green-red) and $b^*$ (blue-yellow) channels.
   - Compute adaptive thresholding or Otsu thresholding on masked channels to produce binary lesion mask $M_{\text{lesion}}$.
4. **Ratio Computation**:
   Count positive pixels: $A_{\text{leaf}} = \sum M_{\text{leaf}} > 0$ and $A_{\text{lesion}} = \sum M_{\text{lesion}} > 0$. Calculate $S = (A_{\text{lesion}} / A_{\text{leaf}}) \times 100$.
5. **Severity Classification**:
   Read thresholds from project configuration (`severity_config.json`):
   - $S < 10.0\% \implies \text{Low}$
   - $10.0\% \le S \le 30.0\% \implies \text{Medium}$
   - $S > 30.0\% \implies \text{High}$
   Include disclaimer metadata: `"provisional_prototype_threshold": true`.

---

## 5. Project-Specific Architecture Rules
- **Healthy is Distinct**: Never assign a severity tier (Low/Medium/High) to a healthy plant. Healthy is a condition, not a severity level.
- **Configurability**: Severity boundary percentages ($10\%$, $30\%$) must be loaded from a configuration file or parameter dictionary, never hardcoded in deep logic.
- **Lightweight First**: Start with robust OpenCV color-space contour pipelines. Do not introduce heavy segmentation models unless OpenCV pipelines prove inadequate on test data.
- **Transparency**: Every severity output must display the computed numeric percentage alongside the categorical grade.

---

## 6. Input and Output Expectations
- **Inputs**: RGB leaf image, predicted disease label (from MobileNetV3).
- **Outputs**:
  - `condition`: `"Healthy"` or `"Diseased"`.
  - `severity_tier`: `"Low"`, `"Medium"`, `"High"`, or `null` (for Healthy).
  - `lesion_percentage`: Calculated float (e.g., $14.6\%$).
  - `segmented_leaf_area_px`: Integer pixel count.
  - `segmented_lesion_area_px`: Integer pixel count.
  - `is_provisional_threshold`: `True`.
  - `annotated_mask_image`: Binary or colored overlay showing segmented leaf outline and highlighted lesions.

---

## 7. Quality Checklist
- [ ] Healthy leaves return condition "Healthy" with null severity tier.
- [ ] Lesion percentage calculation mathematically prevents division by zero ($A_{\text{leaf}} > 0$).
- [ ] Thresholds are documented as provisional prototype values, not immutable agronomic standards.
- [ ] Lesion mask is strictly bounded within the segmented leaf mask ($M_{\text{lesion}} \subseteq M_{\text{leaf}}$).
- [ ] Annotated visual mask accurately highlights actual visual spots rather than lighting shadows.

---

## 8. Common Mistakes to Avoid
- **Confusing Grad-CAM with Segmentation**: Using Grad-CAM heatmaps to calculate lesion area. Grad-CAM shows coarse model attention, not pixel-accurate lesion boundaries.
- **Treating Healthy as 0% Severity**: Labeling a healthy plant as "Low Severity (0%)" causes confusion among agronomists and farmers.
- **Claiming Universal Clinical Accuracy**: Presenting the 10% and 30% thresholds as scientifically absolute without disclosing that they are prototype calibration boundaries.
- **Shadow Artifacts**: Misinterpreting natural shadows on leaf folds as necrotic lesions.

---

## 9. Testing and Validation Requirements
- Unit test with synthetic images:
  - Solid green circle ($A = 1000$) with no marks $\implies$ Ratio $0.0\% \implies$ Low or Healthy condition.
  - Solid green circle with a brown square ($A = 200$) $\implies$ Ratio $20.0\% \implies$ Medium severity.
  - Solid green circle with brown square ($A = 400$) $\implies$ Ratio $40.0\% \implies$ High severity.
- Validate that changing the threshold dictionary in `severity_config.json` immediately alters the tier boundaries without modifying python code.

---

## 10. Collaboration and Handoff Requirements
- **Handoff to Progression Monitoring**: Provide the numeric lesion percentage $S$ and binary lesion mask for multi-temporal tracking.
- **Handoff to Streamlit Frontend**: Provide the segmented overlay image and the severity badge data (Low = Yellow, Medium = Orange, High = Red, Healthy = Green).
