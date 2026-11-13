---
name: streamlit-uiux
description: Responsible for Streamlit user interface architecture, dual-portal design (Farmer Portal and Expert Dashboard), high-contrast accessible layouts, navigation, Plotly interactive charts, and Folium map rendering for CROPCARE AI.
---

# Streamlit UI/UX Skill — CROPCARE AI

## 1. Role and Responsibilities
The **Streamlit UI/UX** skill designs and builds the complete web presentation layer for CROPCARE AI using **Streamlit**. It delivers an intuitive, accessible dual-portal experience: a simple, visual, high-contrast **Farmer Portal** for instant crop diagnostics and field advice, alongside an analytical **Expert/Agronomist Dashboard** for diagnostic verification, longitudinal progression tracking, and regional outbreak surveillance.

Key responsibilities:
- Architect a multi-page Streamlit application (`st.navigation` or `pages/` directory).
- Build the **Farmer Portal**: single-click leaf photo upload, immediate condition badge (Healthy vs. Diseased), provisional severity indicator (Low, Medium, High), Grad-CAM model explanation overlay, and practical preventive guidance.
- Build the **Expert Dashboard**: verification queue for reviewing AI diagnoses, longitudinal progression curves for registered plants, and regional geodisease surveillance maps.
- Embed interactive data visualizations using **Plotly** (progression timelines, severity distributions, risk radar).
- Integrate **Folium** maps (via `streamlit-folium`) for basic geographical disease report mapping.
- Maintain WCAG-inspired accessibility standards: high-contrast text, clear iconography, legible font sizing, and graceful mobile-responsive layouts.

---

## 2. When to Use This Skill
Activate this skill whenever:
- Designing or adjusting Streamlit UI pages, widgets, forms, or sidebars.
- Integrating backend API responses into user-facing presentation cards and tables.
- Building or refining interactive Plotly charts (e.g., disease progression over time).
- Adding or updating interactive Folium geospatial maps for outbreak tracking.
- Optimizing user feedback loops (e.g., loading spinners, progress bars, uncertainty warnings).

---

## 3. Required Technical Knowledge
- **Web App Framework**: Streamlit (latest version, using modern layout primitives like `st.columns`, `st.tabs`, `st.expander`, `st.metric`).
- **Charting**: Plotly Express and Graph Objects (`plotly.graph_objects`).
- **Mapping**: Folium, `streamlit-folium` component.
- **State Management**: Streamlit session state (`st.session_state`) for multi-page user flows and cached API calls (`@st.cache_data`).
- **HTTP Client**: `requests` or `httpx` to communicate with the FastAPI backend.

---

## 4. Step-by-Step Workflow

```
[User Interaction in Streamlit]
               │
               ▼
1. Page Routing & Session State Initialization (st.session_state)
               │
               ▼
2. Input Ingestion (st.file_uploader, st.camera_input, or parameter forms)
               │
               ▼
3. API Orchestration (Call FastAPI backend with st.spinner)
               │
               ▼
4. Visual Validation & Quality Warnings (Display blur/lighting warnings if present)
               │
               ▼
5. Diagnostic Result Presentation
   ├── Farmer View: Large badges, Grad-CAM toggle, cited actionable advice
   └── Expert View: Raw percentages, inspection history, verification action buttons
               │
               ▼
6. Interactive Visualizations (Plotly progression chart & Folium outbreak map)
```

### Detailed Execution Steps:
1. **Application Structure**:
   ```
   frontend/
   ├── app.py                     # Entry point & navigation routing
   ├── pages/
   │   ├── 1_Farmer_Portal.py     # Diagnostic & advisory interface
   │   ├── 2_Expert_Dashboard.py  # Verification, analytics & review
   │   └── 3_Outbreak_Map.py      # Regional geodisease map
   └── components/
       ├── charts.py              # Plotly progression & risk charts
       ├── maps.py                # Folium map generators
       └── style.py               # Custom CSS & accessibility helpers
   ```
2. **Farmer Portal UX Rules**:
   - Primary action must be obvious: Drag-and-drop or camera photo upload.
   - Display diagnosis clearly:
     - If Healthy: Green badge **"Condition: Healthy"** (no severity grade).
     - If Diseased: Clear disease title, confidence percentage, and colored severity badge (Yellow for Low, Orange for Medium, Red for High) with note: *Provisional Prototype Threshold*.
   - Provide a visual slider or toggle to inspect original leaf vs. Grad-CAM attention heatmap vs. lesion segmentation mask.
3. **Expert Dashboard UX Rules**:
   - Provide a tabular queue of unverified diagnoses with filtering by crop and date.
   - Include one-click actions: "Verify Diagnosis", "Correct Disease Label", "Flag for Retesting".
   - Render multi-inspection progression charts for selected plant IDs using Plotly with uncertainty bands.

---

## 5. Project-Specific Architecture Rules
- **Approved Stack**: Streamlit, Plotly, Folium, `streamlit-folium`, Python.
- **Strictly Prohibited**: No React, Next.js, Vue, Angular, or complex JavaScript SPAs. The entire frontend must remain 100% Python Streamlit.
- **Decoupled Architecture**: Streamlit UI should interact with business logic through the FastAPI REST API (or cleanly isolated service modules if running in local integrated mode).
- **No Unsafe State**: Avoid persisting sensitive secrets or database credentials in Streamlit session state.

---

## 6. Input and Output Expectations
- **Inputs**: User uploaded image files (`st.file_uploader`), form inputs (weather parameters, plant registration tag), API responses from FastAPI.
- **Outputs**:
  - Rendered web pages, interactive HTML charts, embedded Leaflet/Folium map canvases.
  - User feedback forms submitting human expert corrections back to the backend.

---

## 7. Quality Checklist
- [ ] UI displays distinct visual treatments for "Healthy" vs. "Diseased" conditions.
- [ ] Severity badges clearly indicate that thresholds are provisional prototype values.
- [ ] If the backend reports an image quality or capture condition warning, it is prominently surfaced with an `st.warning` banner.
- [ ] Streamlit reruns do not crash when session state keys are uninitialized.
- [ ] The app renders cleanly on both desktop and mobile viewports.

---

## 8. Common Mistakes to Avoid
- **Mixing Up Frontend Frameworks**: Attempting to embed heavy custom React components when standard Streamlit components suffice.
- **Session State KeyErrors**: Accessing `st.session_state['key']` before checking `if 'key' not in st.session_state: st.session_state['key'] = default`.
- **Freezing the UI**: Executing long-running API calls without an `st.spinner("Analyzing leaf pathology...")`.
- **Misleading Map Visualizations**: Plotting exact farm GPS coordinates without displaying farmer privacy notices.

---

## 9. Testing and Validation Requirements
- Manual UI smoke test: Launch `streamlit run app.py` on Windows 11; verify no syntax errors or deprecation warnings appear in the terminal.
- Test responsive layout: Verify components resize gracefully on simulated narrow browser windows.
- Automated component tests using Streamlit's `AppTest` framework (`streamlit.testing.v1.AppTest`) to verify page loads without unhandled exceptions.

---

## 10. Collaboration and Handoff Requirements
- **Handoff to Backend Engineer**: Coordinate on expected JSON payloads for `/diagnose`, `/progression`, and `/reports` endpoints.
- **Handoff to QA Engineer**: Provide test scenarios for both Farmer and Expert user personas to facilitate end-to-end UI verification.

