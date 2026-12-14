# CROPCARE AI

**Intelligent Plant Pathology, Severity Estimation, Longitudinal Monitoring & Agricultural Advisory**

*HackVally 2026 — Problem Statement 01*

---

## 1. Project Overview

**CROPCARE AI** is an edge-efficient, modular agricultural intelligence platform designed to assist smallholder farmers, extension workers, and agronomists with rapid foliar disease diagnosis, objective damage assessment, and actionable management guidance.

Built strictly on a lean Python stack, CROPCARE AI integrates lightweight deep learning (**MobileNetV3**), computer vision (**OpenCV**), relational persistence (**SQLite + SQLAlchemy**), a modern REST API service layer (**FastAPI**), and an accessible presentation dashboard (**Streamlit**).

---

## 2. Problem Statement & Objectives

### The Problem
Foliar plant pathogens threaten global agricultural security, causing significant annual yield reductions. Smallholder farmers face critical bottlenecks:
- **Diagnostic Delay**: Days or weeks to consult a certified plant pathologist, allowing localized infections to expand.
- **Subjective Grading**: Visual severity grading is inconsistent, driving miscalculated chemical applications.
- **Single-Point Inspections**: Lack of objective longitudinal tracking to determine if a crop is recovering, stabilizing, or deteriorating under treatment.
- **Weather Disconnect**: Microclimate conditions (temperature, humidity, leaf wetness) spur sporulation before visible symptoms appear, yet weather context is rarely coupled with visual field diagnostics.
- **Ungrounded Advice**: Generic AI tools and web searches frequently hallucinate unverified remedies, banned pesticides, or unsafe dosages.

### Project Objectives
1. Provide fast, edge-efficient crop disease classification running locally on commodity hardware.
2. Quantify foliar damage percentage and map it to calibrated severity tiers.
3. Track disease progression across multi-temporal inspections of the same registered plant specimen while surfacing uncertainty when capture conditions diverge.
4. Predict pathogen favorability using ambient meteorological observations as an early-warning advisory.
5. Provide grounded agronomic advisory through localized Retrieval-Augmented Generation (RAG) with verified institutional citations (ICAR, SAUs, FAO).
6. Enable regional disease outbreak surveillance with farmer location privacy protection and an expert verification workflow.

---

## 3. Core & Advanced Features

### Core Diagnostic Functionality
- **AI-Powered Plant Disease Detection & Classification**: Pretrained MobileNetV3 backbone fine-tuned via PyTorch transfer learning, accepting $224 \times 224$ RGB leaf images and outputting multi-class probability distributions alongside Grad-CAM visual attention heatmaps.

### Five Mandatory Advanced Features
1. **Disease Severity Estimation**:
   - Healthy foliage is treated as a distinct condition (**Healthy**) with **no severity tier**.
   - Diseased foliage initiates lesion-to-leaf surface area ratio calculation ($S = A_{\text{lesion}} / A_{\text{leaf}} \times 100\%$) mapped to **provisional, configurable prototype tiers**:
     - **Low Severity**: $S < 10\%$
     - **Medium Severity**: $10\% \le S \le 30\%$
     - **High Severity**: $S > 30\%$
   *(Thresholds are provisional prototype values subject to per-crop calibration).*
2. **Same-Plant Disease Progression Monitoring**:
   - Multi-temporal inspection linking restricted strictly to the **identical registered plant ID**.
   - Capture condition validation (sharpness/blur delta, lighting histogram correlation, angle consistency).
   - Rate calculation ($\Delta S / \Delta t$) classifying trajectories into `Recovering`, `Stable`, `Deteriorating`, or `Indeterminate / High Uncertainty` (triggered when provisional reliability score $C < 0.50$).
3. **Environmental Disease-Risk Prediction**:
   - Deterministic agro-climatic favorability engine using temperature, relative humidity, 24h rainfall, and leaf wetness hours.
   - Categorical risk output (`Low`, `Moderate`, `High`).
   - Strict boundary: **environmental risk favorability is an early warning, NOT a physical infection diagnosis**.
4. **Geographical Disease Outbreak Detection & Reporting**:
   - Regional outbreak visualization using interactive Folium map markers and district aggregation.
   - **Configurable Privacy Proposal**: Location obfuscation through coordinate rounding (e.g., 2 decimal places, $\approx 1\text{ km}$ resolution) or spatial jittering to safeguard farmer homestead privacy.
5. **Manual Disease Verification, Expert Correction & Controlled Model Improvement**:
   - Administrative review queue within the Expert Dashboard for plant pathologists and extension officers.
   - Append-only `expert_feedback` table logging corrections without overwriting original AI predictions.
   - Strictly controlled offline dataset curation; **zero automatic retraining on unverified data**.

### Additional Major Module
- **Agricultural Advisory Assistant (LLM + RAG)**: Localized retrieval over curated ICAR and university extension documents (`knowledge_base/`), injecting mandatory source citations and enforcing strict safety guardrails against off-label or banned agrochemicals.

---

## 4. Approved System Architecture

```
Image Upload / Sensor Data
           │
           ▼
[ OpenCV Preprocessing ] ──► Quality, Blur & EXIF Checks
           │
           ▼
[ PyTorch MobileNetV3 ] ──► Condition & Disease Classification
           │
           ├──────────────────────────────┬──────────────────────────────┐
           ▼                              ▼                              ▼
 [ Grad-CAM Attention ]      [ Severity Estimation ]      [ Progression Engine ]
 (Visual Model Focus)        (Lesion/Leaf Ratio S%)       (Same-Plant ΔS / Δt)
           │                              │                              │
           └──────────────────────────────┼──────────────────────────────┘
                                          │
                                          ▼
                                 [ FastAPI REST API ]
                                          │
                  ┌───────────────────────┴───────────────────────┐
                  ▼                                               ▼
       [ SQLite Persistence ]                        [ Streamlit Presentation ]
       └── SQLAlchemy 2.0 ORM                        ├── Farmer Diagnostic Portal
           ├── plants                                ├── Expert Review Dashboard
           ├── inspections                           ├── Plotly Progression Curves
           ├── diagnoses                             ├── Folium Regional Outbreak Map
           ├── environmental_logs                    └── Grounded RAG Advisory Chat
           └── expert_feedback
```

---

## 5. Technology Stack

- **Operating System**: Windows 11
- **Language**: Python 3.11 (Verified: Python 3.11.9)
- **Deep Learning**: PyTorch & Torchvision (MobileNetV3 Large / Small)
- **Computer Vision**: OpenCV (`opencv-python-headless` / `opencv-python`), Pillow, NumPy
- **Data & Metrics**: Pandas, Scikit-learn
- **Backend API**: FastAPI, Uvicorn, Pydantic v2
- **Database**: SQLite 3, SQLAlchemy 2.0 ORM
- **Frontend & UI**: Streamlit (multi-page architecture)
- **Visualizations & Maps**: Plotly, Folium (`streamlit-folium`)
- **Testing**: Pytest, FastAPI `TestClient`
- **Version Control**: Git & GitHub

---

## 6. Windows 11 Setup & Installation

### Step 1: Verify Prerequisites
Open PowerShell and verify installed toolchain versions:
```powershell
python --version   # Must be Python 3.10+ (Verified: 3.11.9)
pip --version      # Must be pip 23+ (Verified: 24.0)
git --version      # Must be Git 2.40+ (Verified: 2.56.0)
```

### Step 2: Create & Activate Virtual Environment
From the project root directory:
```powershell
# Create an isolated virtual environment
python -m venv venv

# Activate on Windows PowerShell
.\venv\Scripts\Activate.ps1
```
*(If PowerShell restricts script execution, run `Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned` once).*

### Step 3: Install Dependencies
Install PyTorch and Torchvision using the official PyTorch CUDA 13.0 wheel index (or use the provided `requirements.txt`):

```powershell
# Option A: Install via requirements.txt
pip install -r requirements.txt

# Option B: Direct install with PyTorch CUDA 13.0 wheel index
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130
pip install fastapi uvicorn pydantic sqlalchemy pillow opencv-python-headless numpy pandas scikit-learn streamlit plotly folium streamlit-folium pytest httpx python-dotenv
```

---

## 7. Running the Application

### Configure Local Environment (`.env`)
Copy `.env.example` to `.env` and set 32+ byte secrets for `CROPCARE_AUTH_SECRET_KEY`, `CROPCARE_PIN_PEPPER`, and `CROPCARE_OTP_PEPPER` (for offline/demo mode without external LLM or SMS APIs, keep `LLM_PROVIDER="mock"` and `CROPCARE_SMS_PROVIDER="mock"`).

### Start the Backend REST API (Terminal 1)
Run the Uvicorn ASGI server from the project root:
```powershell
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```
- API Root: `http://127.0.0.1:8000/`
- Health Check: `http://127.0.0.1:8000/api/health`
- Interactive Swagger UI: `http://127.0.0.1:8000/docs`
- ReDoc Documentation: `http://127.0.0.1:8000/redoc`

### Start the Streamlit Frontend (Terminal 2)
```powershell
.\.venv\Scripts\python.exe -m streamlit run frontend/app.py --server.port 8501 --server.address 127.0.0.1
```
- Farmer & Expert UI: `http://127.0.0.1:8501`
- Sample leaf images for demo uploads: `data/processed/test/<class_name>/`

### Local Academic Demo Authentication (Mock SMS Mode)
Because CROPCARE AI is configured with `CROPCARE_SMS_PROVIDER="mock"` for local development and academic evaluation, real SMS delivery is intentionally not configured and the UI displays:
> *"Notice: Real SMS delivery is not yet configured. Mock/test mode never exposes OTP codes in the UI."*

This warning is expected by design (OTPs are never exposed in the UI or application logs). To register or sign in during a local academic demo (`CROPCARE_ENV=development` or `staging`; **disabled in `production`**):
- **Option A — Direct Demo Sign In (Recommended for Live Faculty Demo):**
  Seed a local demo farmer account and sign in on the **Sign In** tab with Mobile + 4-digit PIN:
  ```powershell
  .\.venv\Scripts\python.exe scripts/demo_auth_helper.py seed-farmer --mobile 9845099002 --pin 4829 --name "Demo Farmer" --lang en
  ```
- **Option B — Demonstrate the 3-Step OTP Registration / Reset UI:**
  1. Click **Send OTP** on the **Register** (or **Forgot PIN**) tab in Streamlit.
  2. Assign a known 6-digit test code to that pending challenge in the local DB:
     ```powershell
     .\.venv\Scripts\python.exe scripts/demo_auth_helper.py set-latest-otp --mobile 9845099002 --otp 123456
     ```
  3. Enter `123456` in **Verify OTP** and set your 4-digit PIN in the UI.

---

## 8. Project Directory Structure

```text
CROPCARE_AI/
│
├── app/                      # FastAPI REST application
│   ├── __init__.py
│   ├── main.py               # Application entrypoint & health check
│   ├── api/                  # REST route controllers
│   ├── core/                 # Configuration & settings
│   ├── database/             # SQLAlchemy models & connection session
│   ├── ml/                   # Model wrappers & inference pipelines
│   ├── services/             # Business logic (vision, severity, risk)
│   └── utils/                # Helper utilities
│
├── frontend/                 # Streamlit presentation application
│   └── .gitkeep
│
├── tests/                    # Automated Pytest suite
│   └── .gitkeep
│
├── data/                     # Local data storage (git-ignored)
│   ├── raw/                  # Raw untouched image archives
│   └── processed/            # Cleaned, standardized image splits
│
├── models/                   # Model checkpoints (.pth, git-ignored)
│   └── .gitkeep
│
├── docs/                     # Team documentation & onboarding
│   └── development/
│       ├── TEAM_ONBOARDING.md
│       ├── ENGINEERING_SKILLS_CATALOG.md
│       └── TEAM_RESPONSIBILITY_MATRIX.md
│
├── .agents/                  # Antigravity engineering skill system
│   ├── skills/               # 15 project-specific skills
│   ├── agents/               # 5 specialist custom agents
│   └── rules/                # 4 shared engineering rules
│
├── PROJECT_SCOPE.md          # Primary architectural specification
├── README.md                 # Project summary and quickstart
└── .gitignore                # Git exclusion patterns
```

---

## 9. Current Development Status

- [x] **Phase 1: Environment & Tooling Verification**: Completed.
  - Windows 11 local runtime verified (Python 3.11.9, pip 24.0, Git 2.56.0).
  - Antigravity 27-file skill, agent, and rule configuration active in `.agents/` and `docs/`.
  - Application skeleton initialized (`app/`, `frontend/`, `tests/`, `data/`, `models/`).
  - MobileNetV3 GPU execution verified.
- [ ] **Phase 2: Dataset Research & Knowledge Base**: Pending.
  - Sourcing permissive crop pathology datasets (CC-BY/CC0).
  - Deduplication via pHash and leakage-free field partitioning pending.
  - Curation of ICAR/SAU disease management documentation pending.
- [ ] **Phase 3: Core AI, Vision & Severity Pipelines**: Scheduled.
- [ ] **Phase 4: Backend REST API & Database Persistence**: Scheduled.
- [ ] **Phase 5: Streamlit Frontend & Geospatial Surveillance**: Scheduled.
- [ ] **Phase 6: End-to-End QA, Security Audit & Demonstration**: Scheduled.

---

## 10. Architectural Principles & Constraints

- **No Premature Complexity**: Strictly no React, Next.js, Redis, Kafka, Kubernetes, or microservices.
- **Scientific Integrity**: No fabricated accuracy numbers, synthetic confusion matrices, or simulated predictions.
- **Explainability Boundary**: Grad-CAM attention maps are visually and conceptually separated from physical lesion segmentation masks.
- **Human-in-the-Loop**: Unverified feedback is never used for automatic model retraining.
- **Data Hygiene**: Simulated test fixtures, sample demo records, and real validated field data remain strictly segregated.
