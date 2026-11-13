# CROPCARE AI — Team Responsibility Matrix (RACI)

**HackVally 2026 — Problem Statement 01**

This matrix defines the distribution of engineering responsibilities across the CROPCARE AI project. Team members may take on multiple responsibilities across different functional areas.

**RACI Definitions**:
- **R — Responsible**: The engineer who performs the implementation and authoring.
- **A — Accountable**: The engineer with final approval and decision-making authority.
- **C — Consulted**: The domain specialist whose input and review is required.
- **I — Informed**: The stakeholder kept updated on progress and interface changes.

---

## 1. Functional Area Assignments

*Note: All assignment fields are initially unassigned. Fill in team member names upon project kickoff.*

| Functional Area | Primary Scope | Primary Assignee (Lead) | Secondary Assignee (Support) |
| :--- | :--- | :--- | :--- |
| **1. AI/ML & Dataset** | Dataset curation, licensing, MobileNetV3 training, loss weighting, checkpoint evaluation | `[ Unassigned ]` | `[ Unassigned ]` |
| **2. Computer Vision** | OpenCV preprocessing, blur detection, Grad-CAM, lesion segmentation, severity estimation | `[ Unassigned ]` | `[ Unassigned ]` |
| **3. Backend & Database** | FastAPI REST routing, Pydantic schemas, SQLite persistence, SQLAlchemy ORM models | `[ Unassigned ]` | `[ Unassigned ]` |
| **4. Frontend & Dashboard** | Streamlit Farmer Portal, Expert Dashboard, Plotly progression charts, Folium maps | `[ Unassigned ]` | `[ Unassigned ]` |
| **5. Agricultural Research & LLM** | ICAR/SAU knowledge curation, IPM protocols, environmental risk rules, RAG advisory | `[ Unassigned ]` | `[ Unassigned ]` |
| **6. Testing & Deployment** | Pytest suites, synthetic fixtures, API verification, security checks, Windows 11 runbooks | `[ Unassigned ]` | `[ Unassigned ]` |
| **7. Project Coordination** | Phase milestone tracking, task handoffs, contract alignment, progress reporting | `[ Unassigned ]` | `[ Unassigned ]` |

---

## 2. Detailed Deliverable RACI Matrix

| Project Deliverable | Associated Skills | AI/ML Lead | CV Lead | Backend Lead | Frontend Lead | Agri/LLM Lead | QA Lead | Coordinator |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Dataset Manifest & Deduplication** | `dataset-engineering` | **R / A** | C | I | I | C | C | I |
| **MobileNetV3 Training & Checkpointing** | `deep-learning` | **R / A** | C | C | I | I | C | I |
| **Image Preprocessing & Blur Detection** | `computer-vision` | C | **R / A** | C | I | I | C | I |
| **Grad-CAM Attention Maps** | `computer-vision` | C | **R / A** | C | C | I | C | I |
| **Lesion Segmentation & Severity Tiers** | `segmentation-severity` | C | **R / A** | C | C | C | C | I |
| **Longitudinal Progression Tracking** | `progression-monitoring` | I | C | **R** | C | I | C | I |
| **FastAPI REST Endpoints** | `backend-engineering` | C | C | **R / A** | C | I | C | I |
| **SQLite Schema & SQLAlchemy Models** | `database-engineering` | I | I | **R / A** | I | I | C | I |
| **Streamlit Farmer Diagnostic Portal** | `streamlit-uiux` | I | C | C | **R / A** | C | C | I |
| **Streamlit Expert Review Dashboard** | `streamlit-uiux` | I | C | C | **R / A** | C | C | I |
| **Environmental Risk Engine** | `environmental-risk` | I | I | C | I | **R / A** | C | I |
| **Folium Regional Outbreak Map** | `geodisease-intelligence` | I | I | C | **R** | C | C | I |
| **Curated Agricultural Knowledge Base** | `agricultural-research` | I | I | I | I | **R / A** | C | I |
| **Grounded LLM + RAG Advisory** | `llm-rag` | C | I | C | C | **R / A** | C | I |
| **Pytest Automated Test Suites** | `qa-testing` | C | C | C | C | C | **R / A** | I |
| **Security, Secrets & Windows 11 Runbooks** | `security-deployment` | I | I | C | I | I | **R / A** | I |
| **Phase Milestones & Handoff Reviews** | `project-coordination` | C | C | C | C | C | C | **R / A** |

---

## 3. Team Member Assignment Log

Use this section to record individual team member assignments and their cross-functional roles:

```markdown
### Team Member 1: [ Full Name ]
- Primary Role: [ e.g., AI/ML Lead ]
- Secondary Roles: [ e.g., Computer Vision ]
- Owned Modules: `models/`, `data/manifests/`
- Assigned Specialist Agent: `ml-engineer`

### Team Member 2: [ Full Name ]
- Primary Role: [ e.g., Backend Lead ]
- Secondary Roles: [ e.g., Database Engineering ]
- Owned Modules: `app/api/`, `app/db/`
- Assigned Specialist Agent: `backend-engineer`

### Team Member 3: [ Full Name ]
- Primary Role: [ e.g., Frontend Lead ]
- Secondary Roles: [ e.g., UI/UX Design ]
- Owned Modules: `frontend/`
- Assigned Specialist Agent: `frontend-engineer`

### Team Member 4: [ Full Name ]
- Primary Role: [ e.g., Agricultural Researcher & LLM Lead ]
- Secondary Roles: [ e.g., Environmental Risk ]
- Owned Modules: `knowledge_base/`, `app/services/risk_engine.py`
- Assigned Specialist Agent: `agricultural-researcher`

### Team Member 5: [ Full Name ]
- Primary Role: [ e.g., QA Lead & Project Coordinator ]
- Secondary Roles: [ e.g., Security & Deployment ]
- Owned Modules: `tests/`, `docs/`, root configs
- Assigned Specialist Agent: `qa-engineer`
```

