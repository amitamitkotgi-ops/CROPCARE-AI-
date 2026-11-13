---
name: dataset-engineering
description: Responsible for dataset discovery, licensing validation, collection, cleaning, perceptual hash duplicate detection, labeling standards, class balancing, leakage-free data splitting, and metadata manifest documentation for CROPCARE AI.
---

# Dataset Engineering Skill — CROPCARE AI

## 1. Role and Responsibilities
The **Dataset Engineering** skill governs all data acquisition, preprocessing, curation, and documentation workflows for the CROPCARE AI agricultural vision platform. It guarantees that all crop pathology datasets used for MobileNetV3 disease classification and lesion segmentation are legally permissible, biologically valid, duplicates-free, and partitioned without data leakage.

Key responsibilities:
- Verify public licenses (CC-BY, CC0, Open Data Commons) for all external crop pathology datasets (e.g., PlantVillage, PlantDoc, regional field datasets).
- Implement image integrity checks, removing corrupted files, truncated bytes, and non-agricultural imagery.
- Execute perceptual hashing (pHash) to detect and remove near-duplicate and re-scaled images across classes.
- Standardize taxonomic folder hierarchies and metadata manifests (`metadata.csv` / `manifest.json`).
- Ensure stratified dataset partitioning into Train, Validation, and Test splits grouped by agricultural field/batch to strictly prevent data leakage.
- Maintain transparent documentation of class distributions, imbalance ratios, and augmentation strategies.

---

## 2. When to Use This Skill
Activate this skill whenever:
- Evaluating new public or proprietary agricultural disease image repositories.
- Ingesting raw field images submitted by partner institutions or agronomists.
- Generating training/validation manifests for PyTorch dataloaders.
- Diagnosing model overfitting caused by dataset leakage or duplicate samples.
- Re-balancing rare crop disease classes through targeted curation or sampling strategies.

---

## 3. Required Technical Knowledge
- **Image Processing**: OpenCV (`cv2`), Pillow (`PIL`), image headers, color spaces (sRGB).
- **Duplicate Detection**: Perceptual hashing algorithms (pHash, dHash, aHash) via Python `imagehash`.
- **Data Partitioning**: Stratified grouping, scikit-learn `GroupKFold` or custom field-level hashing to isolate unseen plants/fields in validation sets.
- **Licensing Compliance**: Understanding Creative Commons licenses (CC0, CC-BY 4.0, CC-BY-SA, versus non-commercial CC-NC).
- **Data Integrity**: SHA-256 checksum generation, JSON schema validation for dataset manifests.

---

## 4. Step-by-Step Workflow

```
[Raw Image Source]
       │
       ▼
1. License & Provenance Verification ──► [Reject non-permissive licenses]
       │
       ▼
2. Image Integrity & Format Sanitization (RGB verification, min 224x224)
       │
       ▼
3. Deduplication (Perceptual Hashing, Hamming distance threshold <= 4)
       │
       ▼
4. Taxonomic Label Normalization (Crop_Host___Disease_Pathogen)
       │
       ▼
5. Field/Batch Grouped Stratified Splitting (Train: 70%, Val: 15%, Test: 15%)
       │
       ▼
6. Metadata Manifest Generation (manifest.json & class_weights.json)
```

### Detailed Execution Steps:
1. **Source Vetting**: Document dataset origin, collection methodology, geographic region, and exact license text. Discard datasets with ambiguous intellectual property rights.
2. **Integrity Validation**: Validate image readability with OpenCV. Confirm image dimensions are at least $224 \times 224$ pixels. Filter out non-leaf artifacts, blank frames, and extreme motion blur.
3. **pHash Deduplication**: Compute 64-bit perceptual hashes for every image. Compare pairwise Hamming distances. Flag images with a distance $\le 4$ as duplicates and retain only the highest-resolution exemplar.
4. **Label Normalization**: Map diverse naming schemes to CROPCARE AI standard format: `<Crop>___<Condition_or_Pathogen>` (e.g., `Tomato___Early_Blight`, `Tomato___Healthy`, `Potato___Late_Blight`).
5. **Leakage-Free Splitting**: When images originate from multi-shot sessions of the same leaf or plant, cluster by plant/session ID. Partition clusters so no individual plant appears in both training and test sets.
6. **Manifest Compilation**: Generate an immutable dataset manifest recording image relative path, SHA-256 hash, assigned split, crop, condition, resolution, and source attribution.

---

## 5. Project-Specific Architecture Rules
- **Stack Constraints**: Use Python standard libraries, OpenCV, and Pillow. Do not integrate external heavy data pipeline frameworks (e.g., DVC, Ray, Spark, Kafka).
- **Prohibited Technologies**: No cloud-managed feature stores, no MongoDB, no unapproved external storage APIs.
- **File System Structure**:
  ```
  data/
  ├── raw/                  # Read-only untouched source archives
  ├── processed/            # Cleaned, standardized images
  │   ├── train/
  │   ├── val/
  │   └── test/
  └── manifests/            # JSON manifests with checksums
  ```
- **No Overwriting**: Never modify `data/raw/` in-place. All transformations output to `data/processed/`.

---

## 6. Input and Output Expectations
- **Inputs**: Raw image folders (`.jpg`, `.jpeg`, `.png`), external archive links, source license documentation.
- **Outputs**:
  - `data/manifests/dataset_manifest_v1.json` detailing split assignments, bounding boxes (if available), and hashes.
  - `data/manifests/class_distribution.json` reporting counts and calculated inverse-frequency class weights for PyTorch loss functions.
  - Verification log detailing removed duplicates and corrupted files.

---

## 7. Quality Checklist
- [ ] Source license is recorded and permits hackathon/research use.
- [ ] All images successfully decode as 3-channel RGB without truncation errors.
- [ ] No two images in different splits share a pHash Hamming distance $\le 4$.
- [ ] Zero plant/session overlap across Train, Val, and Test splits.
- [ ] Class imbalance ratio does not exceed 10:1 without documented mitigation (class weighting).
- [ ] SHA-256 checksum is calculated and stored for every processed image.

---

## 8. Common Mistakes to Avoid
- **Random K-Fold Splitting on Burst Photos**: Randomly splitting sequential burst photos of the same plant leaf between train and test causes extreme data leakage and inflated test metrics.
- **Silent Color Space Inversion**: Ingesting BGR (OpenCV default) and saving as RGB without explicit channel conversion produces distorted models.
- **Ignoring Class Imbalance**: Training on 5,000 healthy images and 50 diseased images without loss weighting leads to a model that predicts "Healthy" blindly.
- **Committing Raw Datasets to Git**: Committing gigabytes of image data to the Git repository. Store only manifests and scripts in version control.

---

## 9. Testing and Validation Requirements
- Unit test dataset loading scripts using synthetic mini-datasets ($10 \times 10$ dummy images).
- Verify that `len(set(train_ids).intersection(set(test_ids))) == 0`.
- Verify deterministic manifest generation by checking that running the split script with a fixed random seed produces identical split assignments.

---

## 10. Collaboration and Handoff Requirements
- **Handoff to ML Engineer**: Provide verified `dataset_manifest_v1.json`, class index mapping (`class_to_idx.json`), and recommended inverse-class weights for loss calculation.
- **Handoff to QA Engineer**: Deliver the test split manifest (`test_manifest.json`) for final model benchmarking.

