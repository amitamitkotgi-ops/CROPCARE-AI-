# CROPCARE AI — Engineering Skills & Agents Catalog

This catalog documents the complete tooling and specialist agent system configured for CROPCARE AI (HackVally 2026, Problem Statement 01).

---

## 1. Project Phase Mapping

| Project Phase | Phase Name | Primary Focus | Involved Skills | Involved Specialist Agents |
| :--- | :--- | :--- | :--- | :--- |
| **Phase 1** | **Tooling & Environment Setup** | Workspace setup, Antigravity skills, rules, environment checks | `project-coordination`, `security-deployment`, `qa-testing` | `qa-engineer` |
| **Phase 2** | **Dataset Curation & Knowledge Base** | Image dataset validation, pHash deduplication, ICAR agronomy docs | `dataset-engineering`, `agricultural-research` | `ml-engineer`, `agricultural-researcher` |
| **Phase 3** | **Core Vision & ML Pipeline** | MobileNetV3 transfer learning, OpenCV, Grad-CAM, severity, progression | `deep-learning`, `computer-vision`, `segmentation-severity`, `progression-monitoring` | `ml-engineer`, `qa-engineer` |
| **Phase 4** | **Backend & Database Services** | FastAPI REST endpoints, Pydantic schemas, SQLite persistence, risk engine | `backend-engineering`, `database-engineering`, `environmental-risk` | `backend-engineer`, `agricultural-researcher` |
| **Phase 5** | **Frontend UI & Geospatial Intelligence** | Streamlit dual-portal, Folium maps, Plotly charts, RAG Q&A | `streamlit-uiux`, `geodisease-intelligence`, `llm-rag` | `frontend-engineer`, `agricultural-researcher` |
| **Phase 6** | **End-to-End QA, Polish & Packaging** | Full integration testing, security audit, user walkthroughs | `qa-testing`, `security-deployment`, `project-coordination` | `qa-engineer` |

---

## 2. Workspace Skills Catalog (15 Skills)

### 01. `dataset-engineering`
- **Responsibility**: Ingestion, license auditing (CC-BY/CC0), pHash duplicate detection, label standardization, and stratified leakage-free partitioning.
- **When to Use**: When adding new image sources, preparing dataloader manifests, or balancing rare disease classes.
- **Required Inputs**: Raw image directories, source license metadata, crop/pathogen taxonomy.
- **Expected Outputs**: `data/manifests/dataset_manifest_v1.json`, class distribution counts, duplicate removal logs.
- **Related Modules**: `data/raw/`, `data/processed/`, `data/manifests/`.

### 02. `deep-learning`
- **Responsibility**: PyTorch MobileNetV3 transfer learning, custom classification head, class-weighted cross-entropy loss, and deterministic checkpointing.
- **When to Use**: When training, fine-tuning, or evaluating disease diagnosis models.
- **Required Inputs**: Processed dataset splits, class index dictionary, training hyperparameter configuration.
- **Expected Outputs**: `models/checkpoints/best_model.pth`, `model_config.json`, test confusion matrix and F1 reports.
- **Related Modules**: `models/`, `app/services/inference.py`.

### 03. `computer-vision`
- **Responsibility**: OpenCV image normalization, resolution checks, EXIF orientation correction, blur detection, and Grad-CAM explainability.
- **When to Use**: When processing incoming uploaded photos, generating attention heatmaps, or assessing capture quality.
- **Required Inputs**: Raw leaf image bytes, trained PyTorch model reference, target class index.
- **Expected Outputs**: Normalized PyTorch tensor, blur/quality metric score, blended Grad-CAM attention overlay image.
- **Related Modules**: `app/services/vision.py`, `frontend/components/`.

### 04. `segmentation-severity`
- **Responsibility**: Isolating leaf surface area, segmenting necrotic/chlorotic lesions, computing damage percentage, and assigning provisional prototype severity tiers.
- **When to Use**: When assessing the physical severity of confirmed diseased foliage.
- **Required Inputs**: RGB leaf image, predicted disease label from classifier.
- **Expected Outputs**: Condition (`Healthy` vs `Diseased`), provisional severity tier (`Low`, `Medium`, `High`, or `null`), computed damage percentage ($S\%$), segmented mask overlay.
- **Related Modules**: `app/services/severity.py`, `app/core/severity_config.json`.

### 05. `progression-monitoring`
- **Responsibility**: Longitudinal tracking of the identical registered plant, multi-temporal image comparison, capture condition validation, and progression rate analysis with uncertainty reporting.
- **When to Use**: When a farmer submits a follow-up photo for an existing registered plant ID.
- **Required Inputs**: Current leaf image, `plant_id`, previous inspection history, current lesion severity.
- **Expected Outputs**: Progression trajectory (`Recovering`, `Stable`, `Deteriorating`, or `Indeterminate`), delta severity ($\Delta S$), reliability score, condition warnings.
- **Related Modules**: `app/services/progression.py`, `app/db/repositories/inspection_repo.py`.

### 06. `backend-engineering`
- **Responsibility**: FastAPI REST architecture, Pydantic v2 schemas, async routing, service orchestration, error handling, and file streaming.
- **When to Use**: When designing, modifying, or integrating REST API endpoints.
- **Required Inputs**: Client HTTP requests, uploaded multipart files, internal service interfaces.
- **Expected Outputs**: Validated OpenAPI-compliant JSON responses, HTTP status codes, structured error envelopes.
- **Related Modules**: `app/api/v1/`, `app/main.py`, `app/schemas/`.

### 07. `database-engineering`
- **Responsibility**: SQLite relational schema design, SQLAlchemy ORM models, indexes, transaction safety, WAL configuration, and expert audit logging.
- **When to Use**: When defining or modifying database tables, repositories, or query aggregations.
- **Required Inputs**: Entity specifications, relationship requirements, query parameters.
- **Expected Outputs**: SQLAlchemy model classes, repository CRUD functions, `data/cropcare.db` schema.
- **Related Modules**: `app/db/models/`, `app/db/repositories/`, `app/db/session.py`.

### 08. `streamlit-uiux`
- **Responsibility**: Multi-page Streamlit presentation layer: accessible Farmer Portal, analytical Expert Dashboard, Plotly charts, and Folium maps.
- **When to Use**: When designing or updating user interface screens, forms, widgets, and diagnostic dashboards.
- **Required Inputs**: Backend API endpoints, user inputs, diagnostic result payloads.
- **Expected Outputs**: Interactive web application pages (`frontend/pages/*.py`), Plotly figures, Folium map views.
- **Related Modules**: `frontend/app.py`, `frontend/pages/`, `frontend/components/`.

### 09. `environmental-risk`
- **Responsibility**: Microclimate disease favorability indices based on temperature, relative humidity, rainfall, and leaf wetness hours.
- **When to Use**: When calculating disease risk scores from weather parameters or evaluating early-warning alerts.
- **Required Inputs**: Crop name, target pathogen, temperature ($^\circ\text{C}$), humidity ($\%$) rainfall ($\text{mm}$), leaf wetness (hours).
- **Expected Outputs**: Disease favorability score ($0.0\text{--}1.0$), categorical risk level (`Low`, `Moderate`, `High`), non-diagnostic disclaimer, preventive cultural advice.
- **Related Modules**: `app/services/risk_engine.py`, `knowledge_base/`.

### 10. `geodisease-intelligence`
- **Responsibility**: Regional disease report aggregation, simple Folium map markers, farmer coordinate obfuscation, and verified vs. unverified status markers.
- **When to Use**: When visualizing outbreak clusters on geographic maps in the UI.
- **Required Inputs**: Historical inspection reports with geographic coordinates and verification flags.
- **Expected Outputs**: Configured `folium.Map` canvas, regional cluster summary tables, privacy-obfuscated coordinate points.
- **Related Modules**: `frontend/components/maps.py`, `app/api/v1/reports.py`.

### 11. `agricultural-research`
- **Responsibility**: Curating verified disease profiles, ICAR/SAU symptom references, Integrated Pest Management (IPM) protocols, and certified chemical/biological treatments.
- **When to Use**: When adding disease profiles, fact-checking treatment recommendations, or populating the RAG knowledge base.
- **Required Inputs**: Crop and pathogen names, institutional literature, extension publications.
- **Expected Outputs**: Structured Markdown files in `knowledge_base/`, active ingredient lists, citation indexes.
- **Related Modules**: `knowledge_base/*.md`.

### 12. `llm-rag`
- **Responsibility**: Grounded agronomic advisory Q&A assistant using localized RAG over `knowledge_base/`, strict prompt grounding, citation injection, and safety guardrails.
- **When to Use**: When implementing or tuning the conversational farmer advisor in Streamlit.
- **Required Inputs**: Farmer question, diagnostic context, local knowledge base documents.
- **Expected Outputs**: Grounded advisory text with institutional citations, or polite refusal for out-of-scope queries.
- **Related Modules**: `app/services/rag_service.py`, `frontend/pages/1_Farmer_Portal.py`.

### 13. `qa-testing`
- **Responsibility**: Pytest test suite architecture, synthetic image fixtures, FastAPI TestClient tests, model evaluation benchmarks, and regression suites.
- **When to Use**: When authoring unit/integration tests, verifying bug fixes, or validating pull requests.
- **Required Inputs**: Target code modules, synthetic test specifications, mock data.
- **Expected Outputs**: Automated test results, coverage metrics, regression test reports.
- **Related Modules**: `tests/conftest.py`, `tests/unit/`, `tests/api/`.

### 14. `security-deployment`
- **Responsibility**: Environment secret management (`.env.example`), file upload security (magic bytes, size checks), Windows 11 runner scripts, and Git repository hygiene.
- **When to Use**: When managing configurations, setting up local execution, or auditing staging diffs for leaked secrets/weights.
- **Required Inputs**: Runtime environment variables, upload streams, Git commit staged files.
- **Expected Outputs**: Validated `Settings` object, safe temporary buffers, clean commit diffs.
- **Related Modules**: `app/core/config.py`, `.env.example`, `.gitignore`.

### 15. `project-coordination`
- **Responsibility**: HackVally 2026 phase roadmap tracking, cross-functional handoff templates, task assignment tracking, and milestone integration.
- **When to Use**: When transitioning between project phases, completing task handoffs, or reviewing deliverables.
- **Required Inputs**: Task status updates, specialist handoff reports, milestone checklists.
- **Expected Outputs**: Completed Technical Handoff Reports, phase completion audits, sprint logs.
- **Related Modules**: `docs/development/`, PR review comments.

---

## 3. Specialist Custom Agents (5 Agents)

| Agent Name | Primary Specialty | Assigned Project Skills | Primary Interface Partner |
| :--- | :--- | :--- | :--- |
| **`ml-engineer`** | MobileNetV3 training, OpenCV preprocessing, Grad-CAM, lesion segmentation, severity estimation | `dataset-engineering`, `deep-learning`, `computer-vision`, `segmentation-severity`, `progression-monitoring` | Backend Engineer (delivers `best_model.pth` & inference wrapper) |
| **`backend-engineer`** | FastAPI REST endpoints, Pydantic schemas, SQLite SQLAlchemy ORM, ML service integration | `backend-engineering`, `database-engineering`, `security-deployment`, `environmental-risk` | Frontend Engineer (delivers API endpoints & contracts) |
| **`frontend-engineer`** | Streamlit dual-portal UI/UX, Plotly progression charts, Folium outbreak maps | `streamlit-uiux`, `geodisease-intelligence`, `progression-monitoring`, `segmentation-severity` | Backend Engineer (consumes API endpoints) |
| **`agricultural-researcher`** | ICAR/SAU agronomic knowledge, IPM practices, environmental risk parameters, RAG knowledge base | `agricultural-research`, `environmental-risk`, `llm-rag` | ML Engineer & Backend Engineer (delivers verified docs & formulas) |
| **`qa-engineer`** | Pytest test suites, synthetic fixtures, API integration tests, model evaluation benchmarks, security review | `qa-testing`, `security-deployment`, `project-coordination` | All Specialists (reviews PRs and verifies deliverables) |

