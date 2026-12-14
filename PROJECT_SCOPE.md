# CROPCARE AI — Project Scope & Architecture Specification

**HackVally 2026 — Problem Statement 01**  
**Project**: CROPCARE AI — Intelligent Plant Pathology, Severity Estimation, Longitudinal Monitoring & Agricultural Advisory  
**Document Version**: 1.0.0  
**Target Environment**: Windows 11 (Verified: Python 3.11.9, pip 24.0, Git 2.56.0)

---

## 1. Project Overview & Problem Statement

### 1.1 The Challenge
Crop diseases represent one of the most critical threats to global agricultural security. According to the Food and Agriculture Organization (FAO), plant diseases cause an estimated 20% to 40% reduction in global crop yields annually [FAO Plant Production and Protection Division; citation marked for verification against official FAOSTAT/IPPC reports]. Smallholder farmers—who produce roughly one-third of the global food supply—face persistent obstacles in diagnosing and managing foliar pathogens:
- **Diagnostic Latency**: Access to certified agronomists or plant pathologists often takes days or weeks, allowing localized fungal or bacterial infections to spread across entire fields.
- **Subjective Damage Assessment**: Traditional visual disease grading is qualitative and inconsistent, leading to miscalculated pesticide applications (under-treatment causing crop failure; over-treatment driving environmental toxicity and chemical resistance).
- **Lack of Temporal Tracking**: Farmers assess crops at a single point in time without objective mechanisms to monitor whether a pathogen is expanding, stabilizing, or responding to treatment.
- **Disconnected Environmental Context**: Favorable microclimate conditions (ambient temperature, humidity, rainfall, leaf wetness) drive fungal sporulation before visible lesions appear, yet weather data is rarely integrated with field diagnostics.
- **Unreliable Digital Advice**: Generic search engines and ungrounded AI models frequently generate hallucinated remedies, obsolete pesticide recommendations, or dangerous chemical dosages without institutional citations.

### 1.2 The Solution
**CROPCARE AI** is an edge-efficient, modular agricultural intelligence platform. It combines lightweight deep learning (**MobileNetV3**), computer vision (**OpenCV**), relational persistence (**SQLite + SQLAlchemy**), a REST service layer (**FastAPI**), and an accessible presentation dashboard (**Streamlit**). The platform provides instant disease diagnosis, objective lesion severity grading, multi-temporal progression tracking on registered plants, agro-climatic risk forecasting, geocoded outbreak surveillance, expert verification workflows, and an institutional-grade advisory assistant grounded through **LLM + RAG**.

---

## 2. Project Objectives & Target Users

### 2.1 Core Project Objectives
1. **Accurate Edge Diagnosis**: Deliver rapid, reliable crop disease classification running efficiently on local commodity hardware without requiring expensive cloud infrastructure.
2. **Quantitative Severity Estimation**: Estimate foliar damage percentage objectively and assign calibrated prototype severity categories.
3. **Longitudinal Health Trajectory**: Monitor registered individual plants across multiple temporal visits to verify treatment efficacy while surfacing uncertainty when photographic conditions diverge.
4. **Predictive Microclimate Risk**: Evaluate ambient weather favorability to alert growers of impending disease pressure before visual symptoms manifest.
5. **Grounded Agronomic Advisory**: Provide actionable, certified Integrated Pest Management (IPM) guidance backed by citations from recognized agricultural authorities (ICAR, State Agricultural Universities, FAO).
6. **Outbreak Intelligence**: Aggregate regional reports to give agricultural officers visibility into emerging disease clusters while safeguarding farmer location privacy.

### 2.2 Target Users & Personas
- **Smallholder Farmers & Growers**:
  - *Need*: Fast, intuitive leaf photo diagnosis, plain-language severity indicators, and clear, safe, non-technical treatment steps.
  - *Interface*: High-contrast, mobile-friendly **Farmer Portal** with one-click image upload.
- **Agricultural Extension Officers & Field Agents**:
  - *Need*: Structured field inspection tools, geographic disease distribution maps, and verification queues to validate farmer-submitted reports.
  - *Interface*: **Expert Dashboard** with batch inspection tools and regional filters.
- **Agronomists & Phytopathology Researchers**:
  - *Need*: Quantitative progression rate tracking, audit history of human corrections, and calibrated severity thresholds for specific cultivars.
  - *Interface*: Detailed analytical views, Plotly time-series curves, and exportable research manifests.

---

## 3. Core Functionality & Five Mandatory Advanced Features

### 3.1 Core Functionality: AI Plant Disease Detection & Classification
- **Technology**: Pretrained **MobileNetV3** (Large or Small) backbone fine-tuned via PyTorch transfer learning.
- **Mechanism**: Accepts normalized $224 \times 224$ RGB leaf images; outputs multi-class probability distributions across target crop disease categories and healthy foliage.
- **Explainability**: Integrated **Grad-CAM** visual attention mapping hooking the final convolutional layer of MobileNetV3 to display where the model focused its feature extraction.
- **Scope**: Serves as the foundational diagnostic engine that triggers downstream severity estimation, advisory, and reporting workflows.

#### Initial Target Disease Classes — Phase 2 Approved

> **Note**: The five classes below represent the approved initial scope for Phase 2 dataset curation and model training. Expansion to additional crops or diseases requires a separate scope approval.

| # | PlantVillage Folder Name | CROPCARE AI Standard Label | Condition | Pathogen |
|---|---|---|---|---|
| 1 | `Tomato___healthy` | `tomato_healthy` | Healthy (no severity) | — |
| 2 | `Tomato___Early_blight` | `tomato_early_blight` | Diseased | *Alternaria solani* |
| 3 | `Tomato___Late_blight` | `tomato_late_blight` | Diseased | *Phytophthora infestans* |
| 4 | `Tomato___Septoria_leaf_spot` | `tomato_septoria_leaf_spot` | Diseased | *Septoria lycopersici* |
| 5 | `Tomato___Bacterial_spot` | `tomato_bacterial_spot` | Diseased | *Xanthomonas* spp. |

**Primary Dataset**: PlantVillage (CC0 Public Domain — Hughes & Salathé, 2015).  
**Secondary Dataset**: PlantDoc — requires per-image source and licence review before use. See `docs/dataset/DATASET_SOURCES.md`.  
**Label Format Convention**: PlantVillage uses three underscores (`___`) between crop and disease name. CROPCARE AI standard labels use lowercase snake_case.  
**Healthy Classification**: `Tomato___healthy` / `tomato_healthy` is classified as a distinct condition. It is **not** a severity tier and carries no severity score.

---

### 3.2 Five Mandatory Advanced Features

#### Advanced Feature 1: Disease Severity Estimation
- **Condition Separation**:
  - **Healthy**: Condition of the plant; leaves exhibit no significant necrotic/chlorotic lesions. Healthy is a distinct condition and has **no severity tier**.
  - **Diseased**: Condition exhibiting symptoms; initiates quantitative severity calculation.
- **Quantitative Measurement**: Computer vision pipeline isolates total leaf area in pixels ($A_{\text{leaf}}$) and active lesion area ($A_{\text{lesion}}$) to compute the damage ratio:
  $$S = \frac{A_{\text{lesion}}}{A_{\text{leaf}}} \times 100\%$$
- **Provisional Severity Tiers**:
  - **Low Severity**: $S < 10\%$
  - **Medium Severity**: $10\% \le S \le 30\%$
  - **High Severity**: $S > 30\%$
- **Scientific Qualification**: All documentation and interfaces explicitly label these thresholds as **provisional, configurable prototype values** designed to be calibrated per crop and pathogen species, not universally immutable botanical constants.

#### Advanced Feature 2: Same-Plant Disease Progression Monitoring
- **Registration**: Each monitored specimen is assigned a unique, immutable `plant_id` with metadata (crop variety, planting date, plot identifier).
- **Same-Plant Mandate**: Multi-temporal photographic comparisons are strictly valid **only** across images of the identical registered plant specimen.
- **Capture Condition Validation**: Before progression metrics are calculated, incoming images are checked against baseline capture conditions:
  - *Sharpness*: Laplacian variance delta check.
  - *Illumination*: LAB L-channel histogram correlation.
  - *Perspective Angle*: Leaf contour perimeter-to-area aspect consistency.
- **Provisional Uncertainty Threshold**: When capture conditions differ significantly ($C < 0.50$), the system flags the progression status as `Indeterminate / High Uncertainty`, preventing misleading clinical claims. The composite score threshold $C = 0.50$ is explicitly designated as a **provisional, configurable prototype threshold** subject to field calibration, not a scientifically established universal constant.
- **Progression Trajectories**: When conditions are comparable ($C \ge 0.50$), the system calculates $\Delta S / \Delta t$ and classifies status as `Recovering`, `Stable`, or `Deteriorating`.

#### Advanced Feature 3: Environmental Disease-Risk Prediction
- **Agro-Climatic Parameters**: Ingests ambient and microclimate measurements: temperature ($^\circ\text{C}$), relative humidity ($\%$) 24-hour rainfall ($\text{mm}$), and leaf wetness duration (hours).
- **Epidemiological Logic**: Implements deterministic, rule-based favorability functions derived from published plant pathology literature (e.g., Wallin System for Late Blight, Castor & Frederiksen models).
- **Categorical Risk Levels**: Classifies microclimate favorability into `Low`, `Moderate`, and `High` risk.
- **Reliability Boundary**: Enforces the strict rule that **environmental disease favorability is NOT a confirmed diagnosis**. It provides an early-warning risk advisory, not proof of active physical infection.

#### Advanced Feature 4: Geographical Disease Outbreak Detection & Reporting
- **Outbreak Mapping**: Visualizes aggregated disease reports across agricultural districts on an interactive **Folium** map.
- **Configurable Privacy Proposal**: To protect farmer location privacy, coordinates are obfuscated using a **configurable privacy proposal** (such as coordinate rounding to 2 decimal places, representing an approximate $\approx 1\text{ km}$ spatial resolution, or adjustable random jittering). This is a configurable prototype proposal rather than a fixed universal requirement.
- **Regional Clustering & Surveillance**: Aggregates reports by administrative district or coordinate bins to detect emerging disease clusters.
- **Simplicity Boundary**: Avoids complex spatial databases or heavy C-based GIS packages (no H3, DBSCAN, PostGIS, or GDAL) in favor of lightweight Python coordinate aggregation.

#### Advanced Feature 5: Manual Disease Verification, Expert Correction & Controlled Model-Improvement Workflow
- **Expert Review Queue**: Agricultural extension officers and plant pathologists access an administrative verification queue within the Streamlit Expert Dashboard.
- **Manual Verification & Correction**: Experts review AI diagnoses against raw field imagery, with capabilities to:
  - Confirm AI diagnoses as "Expert-Verified".
  - Submit corrected disease taxonomy labels and severity ratings.
  - Provide written agronomic review commentary.
- **Audit Immutability**: All corrections are recorded in an append-only `expert_feedback` table; original model predictions are never overwritten or erased.
- **Controlled Offline Model Improvement**: Human-corrected records are isolated. The system strictly prohibits automatic retraining on unverified data. Retraining datasets may only be curated through controlled, offline export of verified expert records that undergo thorough quality audits before model retraining.

---

## 4. Additional Major Project Module: Agricultural Advisory Assistant (LLM + RAG)

### 4.1 Knowledge Retrieval Architecture
The advisory assistant operates strictly as a **Retrieval-Augmented Generation (RAG)** pipeline grounded in verified local documents:
- **Curated Knowledge Base**: Markdown documents in `knowledge_base/` curated by the Agricultural Researcher, covering pathogen etiology, symptomology, cultural practices, biological controls, and approved chemical treatments.
- **Authoritative Provenance**: Grounded exclusively in publications from the Indian Council of Agricultural Research (ICAR), State Agricultural Universities (SAUs), FAO, and recognized university extension bulletins.
- **Local Retrieval**: Pure Python vector or keyword search (in-memory embeddings or SQLite FTS5) without external cloud vector databases (no Pinecone, Weaviate, or Milvus).

### 4.2 Citations and Safety Guardrails
- **Mandatory Institutional Citations**: Every generated agronomic recommendation must cite the specific institutional document from which it was synthesized.
- **Zero Hallucinated Agrochemicals**: The model is forbidden from suggesting unverified folk remedies, banned chemicals (e.g., WHO Class-Ia/Ib toxins), or off-label pesticide dosages.
- **Strict Out-of-Scope Refusal**: Queries unrelated to agriculture or queries requesting diagnoses without a processed leaf photo are rejected with a standardized safe refusal message.

---

## 5. Approved Technology Stack

The project operates under a strictly approved, dependency-lean technology stack:

| Layer | Approved Technology | Purpose / Scope |
| :--- | :--- | :--- |
| **Operating System** | **Windows 11** | Verified execution environment (Python 3.11.9, pip 24.0, Git 2.56.0). |
| **Language Runtime** | **Python 3.11** | Core programming language across all modules. |
| **Deep Learning** | **PyTorch & Torchvision** | MobileNetV3 transfer learning, training loops, state checkpointing (`.pth`). |
| **Computer Vision** | **OpenCV (`cv2`) & Pillow** | Image validation, EXIF normalization, blur detection, Grad-CAM, segmentation. |
| **Numerical & Data** | **NumPy, Pandas, Scikit-learn** | Tensor operations, dataset manifests, confusion matrices, evaluation metrics. |
| **Backend REST API** | **FastAPI & Uvicorn** | Async REST service layer, multipart streaming, dependency injection. |
| **Validation Schemas** | **Pydantic v2** | Request/response DTOs, environment settings, and data contracts. |
| **Database & ORM** | **SQLite 3 & SQLAlchemy 2.0** | Relational persistence, WAL mode, ACID transactions, audit logging. |
| **Frontend UI** | **Streamlit** | Multi-page accessible web interface (Farmer Portal & Expert Dashboard). |
| **Visualizations** | **Plotly** | Interactive progression curves, severity breakdown charts. |
| **Geospatial Mapping** | **Folium (`streamlit-folium`)** | Interactive regional disease outbreak mapping with privacy blurring. |
| **Automated Testing** | **Pytest & TestClient** | Unit, integration, and API test suites with synthetic fixtures. |
| **Version Control** | **Git & GitHub** | Feature branch discipline, code reviews, and handoff tracking. |

---

## 6. Approved System Architecture

```
                                  [ Farmer / Expert User ]
                                             │
                                             ▼
                                  [ Streamlit Frontend ]
                                  ├── Farmer Portal
                                  ├── Expert Dashboard
                                  └── Regional Outbreak Map
                                             │
                                    HTTP REST / JSON
                                             │
                                             ▼
                                     [ FastAPI Backend ]
                                             │
              ┌──────────────────────────────┼──────────────────────────────┐
              │                              │                              │
              ▼                              ▼                              ▼
      [ Vision Service ]            [ Relational Data ]            [ Advisory Service ]
   ├── Image Validation & EXIF      └── SQLAlchemy ORM             └── Local RAG Engine
   ├── Blur & Quality Checks                 │                              │
   └── Grad-CAM Generator                    ▼                              ▼
              │                       [ SQLite 3 DB ]              [ Curated Docs ]
              ▼                     (data/cropcare.db)           (knowledge_base/*.md)
     [ PyTorch Inference ]          ├── plants                              │
   └── MobileNetV3 (.pth)           ├── inspections                         ▼
              │                     ├── diagnoses                   [ LLM Generator ]
              ▼                     ├── environmental_logs         (Grounded + Cited)
    [ Severity & Progression ]      └── expert_feedback
   ├── Lesion Segmentation Mask
   ├── Provisional Ratio (S%)
   └── Delta S / Delta t
```

### Module Interactions
1. **Diagnostic Path**: Image Upload $\to$ Vision Preprocessing (blur/EXIF checks) $\to$ MobileNetV3 Classifier $\to$ Grad-CAM & Lesion Segmentation $\to$ FastAPI Router $\to$ SQLite Database $\to$ Streamlit UI.
2. **Environmental Risk Path**: Weather Parameters $\to$ Risk Engine $\to$ Pathogen Favorability Score $\to$ Database $\to$ Dashboard Alert.
3. **Progression Path**: Follow-up Photo + `plant_id` $\to$ Capture Condition Validation $\to$ Historical Query $\to$ Progression Rate & Uncertainty Assessment $\to$ Plotly Trendline.
4. **Outbreak & Verification Path**: Aggregated Inspections $\to$ Coordinate Obfuscator $\to$ Folium Marker Map $\to$ Agronomist Review $\to$ `expert_feedback` Table.

---

## 7. Initial Working Prototype Milestone (Vertical Slice)

The objective of the Initial Working Prototype is to prove the end-to-end viability of the approved architecture with a fully functional vertical slice:
1. **Image Upload**: Farmer uploads a leaf photograph through the Streamlit interface.
2. **Quality Validation**: OpenCV validates minimum resolution ($\ge 224 \times 224$), corrects EXIF rotation, and computes Laplacian variance for motion blur.
3. **Actual Model Inference**: PyTorch executes an actual trained MobileNetV3 model checkpoint (`models/checkpoints/best_model.pth`).
4. **Top-3 Predictions**: Interface renders the top-3 predicted conditions with genuine softmax confidence percentages.
5. **Grad-CAM Attention**: Streamlit renders a toggleable Grad-CAM heatmap overlay showing model focus areas.
6. **SQLite Persistence**: FastAPI automatically saves the inspection record, metadata, and diagnosis in the local SQLite database.
7. **Inspection History**: The UI queries SQLite and renders the chronological inspection history for the user session.

---

## 8. Complete Development Lifecycle Phases & Feature Milestones

```
Phase 1: Environment & Tooling Setup (Current)
   │
   ▼
Phase 2: Dataset Curation & Agricultural Knowledge Base
   │
   ▼
Phase 3: Core AI, Computer Vision & Severity Pipelines (Features 1 & 2)
   │
   ▼
Phase 4: Backend REST API, Database & Risk Engine (Feature 3)
   │
   ▼
Phase 5: Frontend UI, Geospatial Surveillance & Expert Workflows (Features 4 & 5 + LLM/RAG)
   │
   ▼
Phase 6: End-to-End QA, Security Verification & Demo Packaging
```

### Detailed Phase & Milestone Breakdown

- **Phase 1: Environment & Tooling Setup**
  - Milestone 1.1: Verify Windows 11 tooling (Python 3.11, pip, Git).
  - Milestone 1.2: Establish `.agents/` customization system (15 skills, 5 agents, 4 rules).
  - Milestone 1.3: Create `PROJECT_SCOPE.md` and onboarding documentation.
- **Phase 2: Dataset Curation & Agricultural Knowledge Base**
  - Milestone 2.1: Audit public dataset licensing (CC-BY/CC0); execute pHash deduplication.
  - Milestone 2.2: Stratify dataset into leakage-free train/val/test splits grouped by field/session.
  - Milestone 2.3: Curate ICAR/SAU agricultural knowledge profiles in `knowledge_base/`.
- **Phase 3: Core Vision, AI Classification & Early Advanced Feature Pipelines**
  - Milestone 3.1 (Core Diagnostic AI): Train MobileNetV3 with class-weighted loss and Cosine Annealing; export `best_model.pth`; implement OpenCV preprocessing and Grad-CAM hooks. Testing: Evaluate classification metrics on held-out test split.
  - Milestone 3.2 (Mandatory Advanced Feature 1 — Disease Severity Estimation): Implement leaf and lesion segmentation, ratio calculation ($S\%$), and provisional severity tiers ($<10\%$, $10\text{--}30\%$, $>30\%$) with Healthy distinct. Testing: Unit test with synthetic leaf fixtures with known geometric lesion areas.
  - Milestone 3.3 (Mandatory Advanced Feature 2 — Same-Plant Progression Monitoring): Implement plant registration, multi-temporal image linking, capture condition checks (blur, lighting, angle), delta calculation ($\Delta S / \Delta t$), and provisional uncertainty thresholding ($C < 0.50$). Testing: Unit test with synthetic temporal image pairs under varying simulated blur and lighting shifts.
- **Phase 4: Backend REST API, Database Persistence & Risk Engine**
  - Milestone 4.1: Design SQLAlchemy models and initialize `data/cropcare.db` with WAL mode and foreign key enforcement.
  - Milestone 4.2 (Mandatory Advanced Feature 3 — Environmental Disease-Risk Prediction): Implement rule-based agro-climatic risk engine using temperature, relative humidity, rainfall, and leaf wetness duration. Testing: Parametric unit tests asserting deterministic risk categorization and disclaimer attachment across boundary inputs.
  - Milestone 4.3: Implement FastAPI routers (`/diagnose`, `/severity`, `/progression`, `/risk`, `/reports`) with threadpool offloading. Testing: Pytest `TestClient` endpoint verification.
- **Phase 5: Frontend UI, Geospatial Outbreak Surveillance, Expert Workflows & Advisory**
  - Milestone 5.1: Build accessible Streamlit Farmer Portal with image upload, diagnosis badges, and provisional severity indicators.
  - Milestone 5.2 (Mandatory Advanced Feature 4 — Geographical Disease Outbreak Detection & Reporting): Implement regional report aggregation and interactive Folium mapping with configurable privacy proposal (coordinate rounding). Testing: Verify spatial grouping, empty-set handling, and that raw GPS coordinates are never rendered.
  - Milestone 5.3 (Mandatory Advanced Feature 5 — Manual Disease Verification, Expert Correction & Controlled Model Improvement): Build Expert Review Dashboard queue, append-only `expert_feedback` table operations, and offline export script. Testing: Verify that submitting expert corrections never overwrites original diagnoses and that auto-retraining is prevented.
  - Milestone 5.4 (Additional Major Module — LLM + RAG Agricultural Advisory Assistant): Implement local retrieval over `knowledge_base/`, strict prompt grounding, and institutional citation injection. Testing: Verify citations appear and out-of-scope queries are rejected.
- **Phase 6: End-to-End QA, Security Verification & Demo Packaging**
  - Milestone 6.1: Execute full automated Pytest test suite across all modules.
  - Milestone 6.2: Complete security audit (upload file bounds, magic bytes, zero Git secrets).
  - Milestone 6.3: Initial working prototype vertical slice demonstrated successfully.
  - Milestone 6.4: Final documentation review and demo script packaging.

---

## 9. Scientific Reliability, Privacy, Security & Testing

### 9.1 Scientific Reliability & Integrity
- **Zero Output Fabrication**: Models must never return hardcoded predictions, synthetic accuracies, or simulated confusion matrices. All reported metrics must reflect real evaluation runs on held-out test splits.
- **Explainability vs. Segmentation**: Grad-CAM outputs must be labeled "Model Attention Map". Physical lesion boundaries must be labeled "Lesion Mask" and generated via segmentation.
- **Favorability vs. Infection**: High environmental risk indicates microclimate suitability for spore germination; it must never be presented as physical proof of disease.
- **Unverified Feedback Isolation**: Human corrections submitted by experts are stored in `expert_feedback`. They must **never** be used to automatically retrain models without an offline validation and vetting cycle.

### 9.2 Privacy & Location Obfuscation
- **Farmer Privacy**: Raw GPS coordinates collected during inspection uploads must never be displayed publicly on public-facing maps.
- **Configurable Privacy Proposal**: Map coordinates are obfuscated using a configurable privacy proposal (such as coordinate rounding to 2 decimal places, representing an approximate $\approx 1\text{ km}$ spatial resolution, or adjustable random jittering). This is explicitly treated as a configurable prototype proposal rather than a fixed universal requirement.
- **Data Minimization**: No personally identifiable information (PII) beyond plant identifiers and general district locations is required for diagnostic operations.

### 9.3 Security Safeguards
- **File Upload Hardening**:
  - Maximum upload size capped at $10\text{ MB}$.
  - Binary magic byte validation (verifying true JPEG/PNG headers regardless of file extension).
  - Decompression bomb protection via `PIL.Image.MAX_IMAGE_PIXELS = 10_000_000`.
  - Files saved using random UUID filenames to prevent path traversal attacks.
- **Secret Isolation**: All credentials and runtime settings parsed via Pydantic `BaseSettings` from local `.env` files. Zero secrets permitted in version control.

### 9.4 Automated Testing Strategy
- Automated test suite built with **Pytest** covering:
  - Unit tests for vision math, blur detection, severity percentages, and risk formulas.
  - Integration tests for SQLAlchemy models, transactions, and SQLite WAL pragmas.
  - API endpoint testing using FastAPI `TestClient` for payloads, status codes, and error envelopes.
  - Invariant testing: asserting probabilities sum to $1.0$, masks are bounded by leaf contours, and division-by-zero errors are impossible.

---

## 10. Explicit Project Constraints

The following constraints are strict and non-negotiable for all team members and AI agents:
1. **NO React, Next.js, Vue, or Angular**: The frontend is 100% Python Streamlit.
2. **NO Redis, Memcached, or External Caches**: Local caching relies solely on Python memory or SQLite.
3. **NO Kafka, RabbitMQ, or Celery**: No external asynchronous message brokers.
4. **NO Kubernetes, Helm, or Docker Daemons for Local Dev**: System runs natively on Windows 11.
5. **NO Microservices**: The platform is built as a clean, cohesive modular monolith.
6. **NO Fabricated Metrics**: Never claim unverified accuracies or falsified evaluation results.
7. **NO Automatic Retraining**: Never auto-retrain neural networks on raw user inputs or unverified feedback.
8. **Clear Data Distinction**: The team must always explicitly label and separate **simulated/synthetic data** (for testing), **sample data** (for demonstrations), and **real validated field data** (for production benchmarks).

---

## 11. Team Collaboration & GitHub Workflow

### 11.1 Branching Strategy
- `main`: Protected production branch. Direct commits are forbidden.
- `feature/<domain>-<short-description>`: Dedicated branches for new capabilities (e.g., `feature/ml-mobilenet-head`, `feature/cv-gradcam-hooks`).
- `fix/<issue-description>`: Dedicated branches for bug repairs.

### 11.2 Pull Request & Review Protocol
Every merge into `main` requires a formal Pull Request that includes:
1. A summary of modified modules and deliverables.
2. Evidence of passed Pytest automated test executions (`pytest tests/ -v`).
3. A completed **Technical Handoff Report** defining inputs, outputs, and interface contracts.
4. Sign-off from the QA Engineer and relevant domain specialist.

### 11.3 Workspace Customization Reuse
All team members operate under the shared Antigravity configurations checked into version control:
- 15 Project Skills in `.agents/skills/`
- 5 Specialist Agents in `.agents/agents/`
- 4 Project Rules in `.agents/rules/`
- Governance Docs in `docs/development/`

---

## 12. Definition of Done (DoD) by Development Phase

| Phase | Phase Name | Definition of Done (DoD) Criteria |
| :---: | :--- | :--- |
| **Phase 1** | **Tooling & Setup** | • Windows 11 runtime verified (Python 3.11, pip, Git).<br>• All 27 Antigravity customization files created and validated.<br>• `PROJECT_SCOPE.md` approved and committed.<br>• Directory structure established without application code. |
| **Phase 2** | **Dataset & Knowledge** | • Datasets audited with verified permissive licenses (CC-BY/CC0).<br>• pHash duplicate detection executed with Hamming threshold $\le 4$.<br>• Leakage-free train/val/test manifests generated with SHA-256 hashes.<br>• ICAR/SAU disease profiles curated in `knowledge_base/`. |
| **Phase 3** | **Vision & ML Pipeline (Features 1 & 2)** | • MobileNetV3 trained deterministically and checkpointed (`best_model.pth`).<br>• Unbiased test evaluation report produced (precision, recall, F1).<br>• OpenCV preprocessing, blur detection, and Grad-CAM hooks verified.<br>• **Advanced Feature 1 (Severity Estimation)**: Leaf/lesion segmentation and provisional prototype severity tiers ($<10\%$, $10\text{--}30\%$, $>30\%$) unit tested with synthetic fixtures.<br>• **Advanced Feature 2 (Progression Monitoring)**: Same-plant longitudinal tracking, capture condition checks, and provisional uncertainty threshold ($C < 0.50$) unit tested with synthetic temporal pairs. |
| **Phase 4** | **Backend & Database (Feature 3)** | • SQLite database initialized with SQLAlchemy models, WAL mode, and foreign keys.<br>• **Advanced Feature 3 (Environmental Risk Prediction)**: Agro-climatic favorability engine unit tested with parametric boundary inputs and non-diagnostic disclaimers.<br>• FastAPI routers implemented with typed Pydantic v2 schemas and threadpool offloading.<br>• Pytest `TestClient` endpoint tests achieve 100% passing status. |
| **Phase 5** | **Frontend & Workflows (Features 4 & 5 + LLM/RAG)** | • Streamlit Farmer Portal operational with condition/severity badges.<br>• **Advanced Feature 4 (Geographical Outbreak Detection & Reporting)**: Folium regional outbreak map functional with configurable coordinate privacy proposal and district aggregation.<br>• **Advanced Feature 5 (Manual Verification, Expert Correction & Controlled Model Improvement)**: Expert review queue active with immutable `expert_feedback` audit logging and strict isolation preventing automatic retraining.<br>• **Additional Major Module (LLM + RAG Advisory)**: Local RAG assistant grounded with institutional citations and out-of-scope refusals. |
| **Phase 6** | **QA, Polish & Demo** | • Full automated Pytest suite passes cleanly without warnings.<br>• Security audit confirms zero secrets or unvalidated upload paths.<br>• Initial working prototype vertical slice demonstrated successfully.<br>• End-to-end documentation verified on Windows 11. |

