---
name: progression-monitoring
description: Responsible for plant registration, multi-temporal image comparison of the same registered plant, capture condition validation, uncertainty estimation, and longitudinal disease progression tracking for CROPCARE AI.
---

# Progression Monitoring Skill — CROPCARE AI

## 1. Role and Responsibilities
The **Progression Monitoring** skill tracks the longitudinal health trajectory of specific plants over time. It links multi-temporal photographic inspections of the **same registered plant ID**, evaluates capture condition consistency (lighting, perspective angle, blur, and scale), computes the infection severity rate of change ($\Delta S / \Delta t$), and classifies progression status while explicitly reporting uncertainty when environmental or photographic variations make direct comparison unreliable.

Key responsibilities:
- Manage the registered plant lifecycle (`plant_id`, species/cultivar, plot/pot location, registration timestamp).
- Pair chronological inspection records $(T_0, T_1, \dots, T_n)$ strictly belonging to the identical plant specimen.
- Perform capture condition validation: check blur differences, illumination/histogram shifts, and apparent leaf angle/aspect ratio differences.
- Compute the progression delta $\Delta S = S_{t_2} - S_{t_1}$ across elapsed time $\Delta t$.
- Classify progression trajectory into four operational states:
  - **Recovering**: Significant decrease in active lesion area ($\Delta S < -\epsilon$).
  - **Stable**: Minimal or no change in infected proportion ($|\Delta S| \le \epsilon$).
  - **Deteriorating**: Significant expansion of lesion area or newly infected foliage ($\Delta S > +\epsilon$).
  - **Indeterminate / High Uncertainty**: Capture conditions (lighting, angle, blur) differ too drastically for reliable comparison.
- Formulate explicit uncertainty flags and guidance when photographic conditions diverge.

---

## 2. When to Use This Skill
Activate this skill whenever:
- A farmer or field researcher registers a new monitored plant specimen.
- A follow-up photo is uploaded for an existing registered plant ID.
- Generating longitudinal health trend graphs and progression curves in the frontend.
- Evaluating whether an applied cultural or chemical treatment is working.
- Checking image comparability before calculating disease progression metrics.

---

## 3. Required Technical Knowledge
- **Image Comparison & Homography**: Feature detection (ORB / SIFT), image alignment, structural similarity index (SSIM).
- **Photometric Consistency**: Color histogram correlation, luminance variance, exposure compensation.
- **Longitudinal Statistics**: Time-series progression rate $\frac{\Delta S}{\Delta t}$ (% damage increase/decrease per day).
- **Uncertainty Quantification**: Heuristic multi-factor confidence scoring based on blur delta, lighting divergence, and perspective distortion.

---

## 4. Step-by-Step Workflow

```
[Follow-Up Image + Plant ID + Timestamp]
                    │
                    ▼
1. Plant & History Lookup (Retrieve baseline T_0 and preceding T_{n-1} records)
                    │
                    ▼
2. Capture Condition Validation
   ├── Sharpness comparison (Laplacian delta)
   ├── Illumination comparison (LAB L-channel histogram correlation)
   └── Geometric/Angle consistency (Aspect ratio & leaf contour similarity)
                    │
                    ▼
3. Comparability Assessment:
   ├── If divergence > threshold ──► [Set State: INDETERMINATE, Flag: High Uncertainty]
   └── If divergence <= threshold ──► [Proceed to Progression Computation]
                    │
                    ▼
4. Progression Rate Computation (ΔS = S_t2 - S_t1, rate = ΔS / days)
                    │
                    ▼
5. Status Classification (Recovering, Stable, Deteriorating) + Confidence Interval
                    │
                    ▼
6. Persist Inspection Record in Database & Update Plant Summary
```

### Detailed Execution Steps:
1. **Specimen Verification**: Verify that the submitted inspection references a valid, active `plant_id`. Query previous inspection records ordered chronologically.
2. **Capture Condition Checks**:
   - *Blur Check*: Compute Laplacian variance $\sigma^2_1$ and $\sigma^2_2$. If either is $< 80$ or $|\sigma^2_1 - \sigma^2_2| / \max(\sigma^2_1, \sigma^2_2) > 0.60$, flag blur disparity.
   - *Lighting Check*: Extract L-channel from LAB color space. Compute histogram correlation $R(H_1, H_2)$. If $R < 0.65$, flag severe lighting divergence.
   - *Angle/Scale Check*: Compare contour perimeter-to-area ratio of segmented leaves. If ratio diverges by $> 40\%$, flag severe perspective angle disparity.
3. **Uncertainty Scoring**:
   Calculate a capture reliability score $C \in [0.0, 1.0]$:
   $$C = 0.4 \times R_{\text{lighting}} + 0.3 \times (1 - \delta_{\text{blur}}) + 0.3 \times (1 - \delta_{\text{geometry}})$$
   If $C < 0.50$, assign status `Indeterminate` and warn the user: "Capture conditions (lighting/angle) differ significantly from previous photo. Progression rate has low certainty."
4. **Trajectory Calculation**:
   If $C \ge 0.50$, calculate $\Delta S = S_2 - S_1$. Using tolerance threshold $\epsilon = 3.0\%$:
   - $\Delta S < -3.0\% \implies \text{Recovering}$
   - $-3.0\% \le \Delta S \le +3.0\% \implies \text{Stable}$
   - $\Delta S > +3.0\% \implies \text{Deteriorating}$
5. **Timeline Update**: Record date, raw severity, progression delta, reliability score, and notes in the SQLite inspections table.

---

## 5. Project-Specific Architecture Rules
- **Same Registered Plant Mandate**: Never compare photos across different `plant_id`s or unverified arbitrary uploads. Progression is only valid longitudinally on the identical plant specimen.
- **Mandatory Uncertainty Disclosure**: Never output a definitive progression trajectory ("Your plant is 15% worse") if capture condition checks fail. The system must report the uncertainty and explain why (e.g., flash used, extreme angle, partial leaf out of frame).
- **Zero External Tracking Cloud Dependencies**: All historical inspection tracking runs against the local SQLite database.

---

## 6. Input and Output Expectations
- **Inputs**:
  - `plant_id`: String UUID or integer ID.
  - `current_image`: RGB array of current inspection.
  - `current_severity`: Float lesion percentage $S_t$.
  - `timestamp`: UTC inspection datetime.
- **Outputs**:
  - `progression_status`: `"Recovering"`, `"Stable"`, `"Deteriorating"`, or `"Indeterminate"`.
  - `delta_severity`: Float percentage change ($\Delta S$).
  - `elapsed_days`: Float days between inspections.
  - `daily_progression_rate`: Percentage change per day.
  - `reliability_score`: Float between $0.0$ and $1.0$.
  - `condition_warnings`: List of capture condition discrepancies (e.g., `["Significant lighting shift detected", "Severe angle disparity"]`).

---

## 7. Quality Checklist
- [ ] Comparison is strictly restricted to records sharing the identical `plant_id`.
- [ ] Discrepant lighting and angle conditions trigger an explicit uncertainty warning.
- [ ] Time intervals are calculated from actual timestamps, not assumed daily cadences.
- [ ] Progression status uses a reasonable noise deadband ($\pm 3\%$) to prevent classifying camera noise as biological progression.
- [ ] Inspection history is preserved immutably (no overwriting previous inspection records).

---

## 8. Common Mistakes to Avoid
- **Cross-Plant Comparisons**: Comparing photos of two different plants in the same field and reporting it as a progression trajectory.
- **Ignoring Sunlight/Shadow Fluctuation**: Harsh noon sunlight compared to dawn shade produces different segmentation results; failing to check lighting correlation leads to false deterioration warnings.
- **Masking Uncertainty**: Suppressing capture condition errors and presenting noisy data as clinical certainty.
- **Missing Baseline**: Allowing progression queries for a newly registered plant with only one photo. Minimum two valid temporal inspections are required for delta calculation.

---

## 9. Testing and Validation Requirements
- Unit test with synthetic image pairs:
  - Identical image repeated with $+10\%$ artificial brown spots $\implies$ classified as `Deteriorating`.
  - Identical image with $50\%$ inverted lighting $\implies$ triggers low reliability score ($C < 0.50$) and `Indeterminate` status.
- Test edge case where follow-up image has timestamp earlier than baseline (raises validation error).

---

## 10. Collaboration and Handoff Requirements
- **Handoff to Database Engineer**: Ensure `plants` and `inspections` relational schema supports foreign keys, indices on `(plant_id, recorded_at)`, and capture metadata fields.
- **Handoff to Frontend Engineer**: Supply chronological trajectory lists formatted for Plotly time-series charts with confidence intervals or uncertainty shading.

