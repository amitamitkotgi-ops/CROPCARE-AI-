---
name: environmental-risk
description: Responsible for environmental weather parameter processing (temperature, humidity, rainfall, leaf wetness), disease-specific microclimate risk logic, and agronomic rule documentation for CROPCARE AI.
---

# Environmental Risk Skill — CROPCARE AI

## 1. Role and Responsibilities
The **Environmental Risk** skill designs, implements, and documents the agro-climatic risk assessment engine of CROPCARE AI. It analyzes ambient and microclimate parameters—temperature, relative humidity, precipitation, and leaf wetness duration—to compute pathogen-specific disease favorability indices, warning farmers before visual symptoms manifest or identifying conducive environments for disease outbreaks.

Key responsibilities:
- Formulate deterministic, rule-based agronomic models for major crop pathogens (e.g., *Phytophthora infestans* / Late Blight, *Alternaria solani* / Early Blight, Powdery Mildew).
- Ingest and validate environmental weather variables:
  - Temperature ($T$ in $^\circ\text{C}$)
  - Relative Humidity ($\text{RH}$ in $\%$)
  - Rainfall ($R$ in $\text{mm}$)
  - Leaf Wetness Duration ($W$ in hours)
- Compute pathogen-specific Disease Favorability Indices (DFI) and categorical risk levels: **Low**, **Moderate**, and **High**.
- Enforce the foundational AI reliability rule: **Environmental disease favorability is NOT a confirmed diagnosis**. A high risk rating indicates weather conditions conducive to spore germination, not that the crop is actively infected.
- Document all formulas with peer-reviewed agronomic references (e.g., Wallin Late Blight system, Castor & Frederiksen Sorghum models, ICAR plant pathology handbooks).

---

## 2. When to Use This Skill
Activate this skill whenever:
- Designing or refining pathogen risk calculation algorithms in `app/services/risk_engine.py`.
- Formulating preventive advisory guidelines triggered by forecasted or observed weather conditions.
- Validating whether a reported disease outbreak aligns with prevailing meteorological conditions.
- Documenting the agronomic formulas and scientific literature citations supporting the risk engine.

---

## 3. Required Technical Knowledge
- **Agro-Meteorology**: Microclimate dynamics, dew point, vapor pressure deficit (VPD), leaf wetness estimation.
- **Epidemiology Models**:
  - *Wallin System for Late Blight*: Relationship between hours of $\text{RH} \ge 90\%$ at specific temperature intervals ($15\text{--}25^\circ\text{C}$).
  - *Guenthner Early Blight Risk Matrix*: Warm temperatures ($24\text{--}29^\circ\text{C}$) combined with alternating wet/dry cycles.
  - *Powdery Mildew Model*: Warm, dry climates with moderate humidity ($15\text{--}27^\circ\text{C}$, $\text{RH} \sim 70\%$) without free water wash-off.
- **Data Modeling**: Pure Python deterministic rules, Pydantic data schemas, JSON rule definition tables.

---

## 4. Step-by-Step Workflow

```
[Environmental Inputs: Temp, Humidity, Rain, Leaf Wetness]
                          │
                          ▼
1. Input Range Validation (Sanity check: e.g., 0 <= RH <= 100%, -10 <= T <= 55)
                          │
                          ▼
2. Pathogen Parameter Lookup (Fetch pathogen-specific threshold curves)
                          │
                          ▼
3. Risk Score Computation (Evaluate thermal & moisture favorability functions)
                          │
                          ▼
4. Categorical Rating Mapping (Low: 0.0-0.33, Moderate: 0.34-0.66, High: 0.67-1.0)
                          │
                          ▼
5. Contextual Preventive Guidance Assembly (Attach verified agronomic cultural advice)
                          │
                          ▼
6. Citation & Reliability Notice Attachment (Explicit disclaimer & reference citations)
```

### Detailed Execution Steps:
1. **Input Normalization & Sanity Check**:
   Validate that parameters conform to physical boundaries:
   - Temperature $T \in [-10.0, 55.0]^\circ\text{C}$
   - Relative Humidity $\text{RH} \in [0.0, 100.0]\%$
   - 24h Rainfall $\ge 0.0\text{ mm}$
   - Leaf Wetness $W \in [0.0, 24.0]\text{ hours}$
2. **Pathogen Rule Evaluation (Example: Tomato/Potato Late Blight)**:
   - *Thermal Factor ($f_T$)*: Optimal at $16\text{--}22^\circ\text{C}$. Score drops sharply below $10^\circ\text{C}$ or above $28^\circ\text{C}$.
   - *Moisture Factor ($f_M$)*: High if $\text{RH} \ge 90\%$ for $\ge 10$ continuous hours, or leaf wetness $\ge 8$ hours.
   - *Combined Favorability Score*: $R = f_T \times f_M \in [0.0, 1.0]$.
3. **Categorical Assignment**:
   - $0.0 \le R < 0.35 \implies \text{Low Risk}$
   - $0.35 \le R < 0.70 \implies \text{Moderate Risk}$
   - $0.70 \le R \le 1.00 \implies \text{High Risk}$
4. **Mandatory Disclaimer Attachment**:
   Every response payload must append:
   `"disclaimer": "Environmental risk score indicates weather suitability for pathogen development. It is an early-warning advisory, NOT a visual diagnosis of active infection."`

---

## 5. Project-Specific Architecture Rules
- **No Remote API Dependencies for Core Calculation**: The risk logic must evaluate deterministically using supplied numerical inputs without requiring mandatory external proprietary weather APIs to run.
- **Clear Separation**: Never merge an environmental risk rating into a visual disease classification result. They are distinct, complementary signals.
- **Source-Backed Only**: Every risk formula must cite at least one recognized university extension or ICAR publication in its docstring.

---

## 6. Input and Output Expectations
- **Inputs**:
  - `crop_name`: String (e.g., `"Tomato"`).
  - `target_disease`: String (e.g., `"Late_Blight"`).
  - `temperature_c`: Float.
  - `relative_humidity_pct`: Float.
  - `rainfall_mm`: Float.
  - `leaf_wetness_hours`: Float.
- **Outputs**:
  - `disease_favorability_score`: Float between $0.0$ and $1.0$.
  - `risk_level`: `"Low"`, `"Moderate"`, or `"High"`.
  - `favorable_conditions_summary`: Text describing which weather factors contributed most.
  - `preventive_actions`: List of cultural and preventive recommendations.
  - `scientific_citation`: Agronomic source citation.
  - `disclaimer`: Non-diagnostic early-warning statement.

---

## 7. Quality Checklist
- [ ] Risk scoring function produces deterministic outputs across all input ranges.
- [ ] Extreme out-of-range weather values raise explicit validation errors.
- [ ] Every pathogen profile includes a documented scientific source citation.
- [ ] The non-diagnostic disclaimer is present in every generated risk report.
- [ ] The engine executes in pure Python without third-party mathematical solver dependencies.

---

## 8. Common Mistakes to Avoid
- **Confusing Risk with Infection**: Telling a farmer their crop has Late Blight because the humidity is 95%. Humidity means high risk of germination, not confirmed presence.
- **Ignoring Extreme Temperatures**: Failing to penalize risk when temperatures exceed thermal lethal thresholds for the pathogen (e.g., $38^\circ\text{C}$ scorching heat suppresses fungal sporulation).
- **Hardcoding Undocumented Magic Numbers**: Writing arbitrary heuristic multipliers without citing the agronomic research they derive from.

---

## 9. Testing and Validation Requirements
- Unit test risk calculation edge cases:
  - $T = 20^\circ\text{C}, \text{RH} = 95\%, W = 12\text{ hrs} \implies$ Late Blight risk must be `High`.
  - $T = 38^\circ\text{C}, \text{RH} = 20\%, W = 0\text{ hrs} \implies$ Late Blight risk must be `Low`.
- Boundary testing: verify inputs like $\text{RH} = -5\%$ or $105\%$ are rejected with validation errors.

---

## 10. Collaboration and Handoff Requirements
- **Handoff to Agricultural Researcher**: Co-verify all pathogen temperature/moisture curves against ICAR and university plant pathology literature.
- **Handoff to Backend & UI Engineers**: Deliver clean Pydantic request/response schemas for `/api/v1/risk` and Streamlit weather input forms.

