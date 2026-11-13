---
name: computer-vision
description: Responsible for OpenCV image ingestion, preprocessing pipelines, resolution and blur validation, color-space transforms, and Grad-CAM visual explainability for CROPCARE AI.
---

# Computer Vision Skill — CROPCARE AI

## 1. Role and Responsibilities
The **Computer Vision** skill manages the visual pipeline of CROPCARE AI using **OpenCV** and **PyTorch**. It processes incoming farmer leaf images, validates image quality (sharpness, dimensions, color fidelity), formats tensors for MobileNetV3 inference, and produces scientifically honest visual explainability through **Grad-CAM**.

Key responsibilities:
- Validate input image formats (`.jpg`, `.jpeg`, `.png`), minimum resolution ($\ge 224 \times 224$), and check for file corruption.
- Correct EXIF orientation tags from mobile camera uploads.
- Detect excessive motion blur or unfocused photography using the Laplacian variance method.
- Perform color space conversions (BGR $\to$ RGB, HSV, LAB) for leaf extraction and preprocessing.
- Implement Grad-CAM (Gradient-weighted Class Activation Mapping) on the final convolutional layer of MobileNetV3.
- Enforce strict conceptual separation between Grad-CAM heatmaps (feature importance) and pixel-level segmentation masks.

---

## 2. When to Use This Skill
Activate this skill whenever:
- Designing or debugging the image input pipeline for FastAPI or Streamlit.
- Adding image quality filters to prevent noisy or unreadable images from reaching the model.
- Generating Grad-CAM visualization overlays for user diagnosis reports.
- Extracting leaf regions from complex field backgrounds using color segmentation or thresholding.
- Normalizing image brightness, contrast, or color balance.

---

## 3. Required Technical Knowledge
- **Core Library**: OpenCV (`cv2`) in Python.
- **Image Mathematics**: Laplacian operator for blur metric, affine transformations, bilinear/bicubic interpolation.
- **Explainable AI (XAI)**: Grad-CAM theory—registering forward and backward hooks on PyTorch `torch.nn.Module` to compute activation gradients:
  $$L^c_{\text{Grad-CAM}} = \text{ReLU}\left( \sum_k \alpha_k^c A^k \right) \quad \text{where} \quad \alpha_k^c = \frac{1}{Z} \sum_i \sum_j \frac{\partial Y^c}{\partial A^k_{i,j}}$$
- **Color Spaces**: RGB, HSV (useful for green plant hue isolation), and LAB (useful for luminance normalization via CLAHE).

---

## 4. Step-by-Step Workflow

```
[Raw Uploaded Image]
         │
         ▼
1. Validation & Orientation Correction (EXIF transpose, dimension check)
         │
         ▼
2. Quality Check: Blur & Exposure Analysis (Laplacian variance < threshold -> Warning)
         │
         ▼
3. Preprocessing (Resize 224x224, BGR to RGB, ImageNet normalization)
         │
         ▼
4. Model Forward Pass & Hook Registration (MobileNetV3 feature activations)
         │
         ▼
5. Grad-CAM Computation (Backprop for target class -> Heatmap extraction)
         │
         ▼
6. Heatmap Post-Processing (Bilinear upsample, Colormap JET/TURBO overlay)
```

### Detailed Execution Steps:
1. **EXIF Normalization**: Check for orientation tags (`0x0112`). Rotate image if taken in portrait/landscape mobile orientations.
2. **Blur Detection**: Convert image to grayscale. Compute the variance of the Laplacian: $\sigma^2 = \text{Var}(\nabla^2 I)$. If $\sigma^2 < 100$, flag image with an image quality warning ("Image appears blurry; diagnosis confidence may be reduced").
3. **Tensor Preprocessing**: Convert BGR to RGB. Resize using `cv2.INTER_AREA` (if downsampling) or `cv2.INTER_LINEAR` (if upsampling) to $224 \times 224$. Normalize pixel values to $[0.0, 1.0]$, then apply ImageNet mean and standard deviation.
4. **Grad-CAM Generation**:
   - Register a forward hook on `model.features[-1]` to save feature activations $A$.
   - Register a backward hook to capture gradients $\frac{\partial Y^c}{\partial A}$.
   - Pass tensor through model, zero gradients, and backward-pass the score of predicted class $c$.
   - Pool gradients spatially across width and height to obtain channel weights $\alpha_k$.
   - Calculate weighted sum of feature maps and apply `ReLU`.
5. **Visual Overlay**: Resize the resulting $7 \times 7$ heatmap back to input image dimensions ($224 \times 224$). Normalize heatmap to $[0, 255]$ and apply `cv2.COLORMAP_JET`. Alpha-blend overlay with original RGB image at $0.4$ opacity.

---

## 5. Project-Specific Architecture Rules
- **Approved Stack**: OpenCV (`opencv-python-headless` for server, `opencv-python` for UI), NumPy, PyTorch.
- **Reliability Rule (CRITICAL)**: Never present a Grad-CAM heatmap as an infection severity mask or lesion segmentation. Grad-CAM shows coarse model attention, not biological lesion boundaries.
- **Path Handling**: Always use `pathlib.Path` for cross-platform Windows 11 compatibility. Never use hardcoded forward/backward slash concatenation.

---

## 6. Input and Output Expectations
- **Inputs**: Raw byte stream or file path of image (`.jpg`, `.jpeg`, `.png`), loaded PyTorch model.
- **Outputs**:
  - Preprocessed PyTorch tensor `torch.Tensor` of shape `(1, 3, 224, 224)`.
  - Quality assessment dictionary: `{"is_blurry": bool, "laplacian_var": float, "resolution": [w, h]}`.
  - Grad-CAM heatmap array (uint8 RGB, dimensions matching input image).
  - Blended explanation image ready for Streamlit rendering or base64 API response.

---

## 7. Quality Checklist
- [ ] Color channels are explicitly converted from BGR to RGB before tensor conversion.
- [ ] EXIF orientation is handled so mobile uploads do not arrive rotated $90^\circ$.
- [ ] Laplacian variance blur detector flags degraded frames without crashing.
- [ ] Grad-CAM forward/backward hooks are cleanly deregistered (`hook.remove()`) to avoid memory leaks.
- [ ] Grad-CAM overlays are labeled as "Model Attention Map", not "Lesion Segmentation".

---

## 8. Common Mistakes to Avoid
- **Assuming BGR is RGB**: Passing OpenCV's default BGR arrays into PyTorch models trained on RGB causes drastically degraded prediction accuracy.
- **Memory Leaks with PyTorch Hooks**: Attaching hooks on every inference call without removing them leads to unbounded RAM growth.
- **Misrepresenting Attention**: Telling a farmer that the red area in a Grad-CAM map is the "infected tissue". It is the region the neural network utilized to make its classification decision.

---

## 9. Testing and Validation Requirements
- Unit test with synthetic blank, sharp, and Gaussian-blurred test images; assert blur detector triggers correctly.
- Test that Grad-CAM output has identical spatial dimensions to the original input image.
- Test that inputting corrupted or zero-byte files raises a handled `ImageValidationError`, not an unhandled crash.

---

## 10. Collaboration and Handoff Requirements
- **Handoff to Backend Engineer**: Deliver clean utility functions: `validate_image_quality()`, `preprocess_image()`, and `generate_gradcam()`.
- **Handoff to Frontend Engineer**: Ensure generated visual overlays are compatible with Streamlit's `st.image()`.

