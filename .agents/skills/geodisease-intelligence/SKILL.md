---
name: geodisease-intelligence
description: Responsible for geographic disease report aggregation, simple Folium map markers, regional outbreak visualization, farmer location privacy protection, and verification status tracking for CROPCARE AI.
---

# Geodisease Intelligence Skill — CROPCARE AI

## 1. Role and Responsibilities
The **Geodisease Intelligence** skill provides regional surveillance of crop pathology outbreaks using simple, robust geographic visualizations in **Folium**. It aggregates localized disease reports, plots basic interactive map markers, displays diagnostic details, protects farmer location privacy through coordinate obfuscation, and visually distinguishes unverified farmer reports from expert-verified outbreak confirmations.

Key responsibilities:
- Aggregate disease diagnosis reports based on administrative regions (district, block, village) or basic coordinate rounding.
- Render clean, interactive maps using **Folium** and `streamlit-folium`.
- Plot individual or grouped report markers with informative HTML popup summaries (crop, disease, date, severity, verification status).
- Enforce **farmer location privacy**: never display exact high-precision GPS coordinates publicly; apply coordinate truncation or gentle random jittering ($\approx 500\text{m}\text{--}1\text{km}$ radius).
- Visually differentiate report verification status:
  - **Expert-Verified**: High confidence icon/color (e.g., solid red/orange marker with checkmark).
  - **Unverified / AI Prediction Only**: Provisional icon/color (e.g., muted amber marker with dashed/question outline).
- Strictly avoid complex spatial indexing libraries (no H3, no DBSCAN, no PostGIS, no heavy GIS packages) in this initial version, keeping the implementation lightweight, transparent, and completely dependency-lean.

---

## 2. When to Use This Skill
Activate this skill whenever:
- Visualizing disease incidence trends across agricultural districts or regions.
- Generating regional outbreak maps in the Streamlit Expert Dashboard or Farmer Portal.
- Aggregating historical report counts per crop and disease type over specified time windows.
- Implementing privacy safeguards before exposing geographic inspection points on public-facing maps.

---

## 3. Required Technical Knowledge
- **Mapping**: Folium (`folium.Map`, `folium.Marker`, `folium.CircleMarker`, `folium.Popup`, `folium.Icon`).
- **Streamlit Integration**: `streamlit_folium.st_folium`.
- **Spatial Aggregation**: Pure Python / Pandas `groupby(['district', 'disease'])` or coordinate binning via simple rounding (`round(lat, 2)`, `round(lon, 2)`).
- **Privacy Engineering**: Differential privacy principles, coordinate obfuscation, jittering techniques.

---

## 4. Step-by-Step Workflow

```
[Raw Diagnosis Reports with Latitude & Longitude]
                        │
                        ▼
1. Privacy Obfuscation (Round coordinates to 2 decimal places / apply ~500m jitter)
                        │
                        ▼
2. Spatial Aggregation (Group by district/location bin and disease type)
                        │
                        ▼
3. Verification Status Partitioning (Separate verified vs. unverified reports)
                        │
                        ▼
4. Folium Map Instantiation (Center map on region bounding box, OpenStreetMap tiles)
                        │
                        ▼
5. Marker Rendering (Add CircleMarkers with color-coded severity & verification icons)
                        │
                        ▼
6. Streamlit Display (Render via st_folium with responsive width/height)
```

### Detailed Execution Steps:
1. **Privacy Protection Protocol**:
   Before sending any coordinate pair to the frontend map:
   ```python
   def obfuscate_coordinates(lat: float, lon: float, jitter_km: float = 0.5) -> tuple[float, float]:
       # Round to 2 decimal places (~1.1 km resolution) to prevent exact farm identification
       blurred_lat = round(lat, 2)
       blurred_lon = round(lon, 2)
       return blurred_lat, blurred_lon
   ```
2. **Basic Spatial Grouping**:
   Query inspections joined with diagnoses from the SQLite database. Group by `(blurred_lat, blurred_lon, disease_name)`. Calculate:
   - Report count ($N$)
   - Average severity
   - Number of verified vs. unverified submissions
3. **Map Construction**:
   - Initialize `folium.Map(location=[center_lat, center_lon], zoom_start=9, tiles="OpenStreetMap")`.
   - Iterate over aggregated clusters. If $N > 1$, place a `folium.CircleMarker` with radius proportional to $\log(N + 1)$.
   - Color code markers:
     - Blue / Green: Low severity or Healthy surveys.
     - Amber: Moderate severity or unverified reports.
     - Crimson: High severity or verified severe outbreaks.
4. **Popup Assembly**:
   Embed clean HTML inside the marker popup:
   - **Crop**: Tomato
   - **Disease**: Early Blight
   - **Total Reports**: 7 (3 Verified by Agronomist)
   - **Status**: Verified Regional Warning

---

## 5. Project-Specific Architecture Rules
- **Approved Stack**: Folium, `streamlit-folium`, Python standard library, Pandas / SQLite.
- **Strictly Forbidden in Initial Version**: Do NOT install or import H3, Uber H3 bindings, GeoPandas, GDAL, Shapely, DBSCAN, or spatial databases (PostGIS). Keep spatial math restricted to basic coordinate rounding and standard bounding-box arithmetic.
- **Privacy Non-Negotiable**: Direct farmer homestead GPS coordinates must never be rendered without obfuscation.
- **Transparency**: The map legend must clearly explain the difference between verified agronomist reports and preliminary unverified submissions.

---

## 6. Input and Output Expectations
- **Inputs**:
  - List of report dictionaries or SQLite query records: `[{"lat": float, "lon": float, "disease": str, "severity": str, "is_verified": bool, "created_at": datetime}]`.
  - Filter parameters (date range, crop filter, verification toggle).
- **Outputs**:
  - Configured `folium.Map` object.
  - Aggregated regional statistics summary table: `[{"district": str, "top_disease": str, "total_cases": int, "verified_count": int}]`.

---

## 7. Quality Checklist
- [ ] No raw, un-obfuscated GPS coordinates are exposed in the HTML map output.
- [ ] Verified reports are visually distinct from unverified AI guesses.
- [ ] Map renders smoothly without requiring heavy external GIS binary drivers.
- [ ] Map popups are cleanly styled and do not overflow viewport bounds.
- [ ] Default map view gracefully handles empty report sets with an informative message.

---

## 8. Common Mistakes to Avoid
- **Overengineering Spatial Algorithms**: Bringing in heavy C-based spatial libraries (GDAL, GEOS, H3) that fail to build on Windows 11 and violate the simplicity constraint.
- **Leaking Precise Farmer Locations**: Showing exact coordinates of a farmer's field on a public map, creating privacy violations.
- **Alarmist Outbreak Maps**: Treating a single unverified user photo as a confirmed regional agricultural epidemic.
- **Hardcoding Map Center**: Hardcoding coordinates to a single city rather than dynamically centering the map around the dataset's bounding box center.

---

## 9. Testing and Validation Requirements
- Unit test coordinate obfuscation: verify that `obfuscate_coordinates(18.520430, 73.856744)` returns coordinates truncated to 2 decimals ($18.52, 73.86$).
- Test map generator with empty dataset: assert that an empty map centers properly and returns without raising an unhandled exception.

---

## 10. Collaboration and Handoff Requirements
- **Handoff to Backend Engineer**: Define the `/api/v1/reports/geospatial` summary endpoint returning binned coordinates and verification counts.
- **Handoff to Streamlit Frontend**: Provide the `render_outbreak_map(reports_data)` component function for clean integration into `pages/3_Outbreak_Map.py`.

