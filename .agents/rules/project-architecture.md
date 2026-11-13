---
description: "Enforces the approved CROPCARE AI technology stack, modular architecture, and simplicity constraints."
---

# Project Architecture Rule — CROPCARE AI

## 1. Approved Technology Stack
All development in the CROPCARE AI workspace must strictly adhere to the following approved technology stack:
- **Programming Language**: Python 3.10+
- **Machine Learning & Deep Learning**: PyTorch, torchvision, MobileNetV3 (Large or Small)
- **Computer Vision**: OpenCV (`cv2`), Pillow (`PIL`), NumPy
- **Backend API**: FastAPI, Uvicorn, Pydantic v2
- **Database & Persistence**: SQLite 3, SQLAlchemy 2.0 ORM
- **Frontend & UI**: Streamlit (latest multi-page architecture)
- **Visualizations & Mapping**: Plotly, Folium (`streamlit-folium`)
- **Knowledge Retrieval & Intelligence**: Local RAG pipeline, SQLite FTS5 / in-memory embeddings
- **Automated Testing**: Pytest, FastAPI `TestClient`
- **Version Control & Collaboration**: Git, GitHub
- **Operating System Environment**: Windows 11

## 2. Mandatory Architectural Constraints
- **Simplicity Over Hype**: Keep all subsystems clean, modular, and easy to run locally on a developer's Windows 11 machine without external server daemons or cloud dependencies.
- **Strictly Prohibited Technologies**:
  - NO React, Next.js, Vue, Angular, or external JavaScript frontend frameworks.
  - NO Redis, Memcached, or external caching tiers.
  - NO Kafka, RabbitMQ, Celery, or external distributed message queues.
  - NO Kubernetes, Helm, Docker Swarm, or complex container orchestrators for local development.
  - NO Microservices: Keep CROPCARE AI as a clean, cohesive modular monolith.
  - NO Heavy Spatial Libraries (H3, PostGIS, GDAL, DBSCAN) for the initial MVP. Basic coordinate rounding and standard Folium markers must be used.
- **Model Storage & Formats**: Standard PyTorch state dictionaries (`.pth`) are mandatory. ONNX and TorchScript exports are optional post-MVP optimizations, not initial prerequisites.

## 3. Directory Layout
The project must adhere to this standardized modular directory structure:
```
CROPCARE_AI/
├── app/                  # FastAPI backend application
│   ├── api/v1/           # REST route endpoints
│   ├── core/             # Configuration & security settings
│   ├── db/               # SQLAlchemy models & repositories
│   └── services/         # Business logic (vision, inference, risk, RAG)
├── frontend/             # Streamlit presentation application
│   ├── app.py            # Main entry point & routing
│   ├── pages/            # Multi-page views (Farmer, Expert, Map)
│   └── components/       # Reusable charts, maps, and UI elements
├── models/               # Model architectures & local checkpoint wrappers
│   └── checkpoints/      # .pth files (excluded from Git)
├── data/                 # Local data storage
│   ├── raw/              # Untouched raw archives (excluded from Git)
│   ├── processed/        # Standardized train/val/test splits (excluded from Git)
│   └── manifests/        # JSON manifests with checksums
├── knowledge_base/       # Curated agricultural reference documents (Markdown)
├── tests/                # Automated Pytest suite (unit, integration, api)
└── docs/                 # Team documentation & onboarding
```

