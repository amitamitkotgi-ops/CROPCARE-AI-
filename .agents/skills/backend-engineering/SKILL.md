---
name: backend-engineering
description: Responsible for FastAPI application architecture, REST API design, Pydantic validation schemas, service layer integration, error handling, and orchestration for CROPCARE AI.
---

# Backend Engineering Skill — CROPCARE AI

## 1. Role and Responsibilities
The **Backend Engineering** skill designs, implements, and maintains the core REST API service layer for CROPCARE AI using **FastAPI**. It encapsulates all machine learning, computer vision, segmentation, progression, risk calculation, and database operations into clean, modular, and well-typed endpoints.

Key responsibilities:
- Structure the FastAPI codebase with clear separation of concerns (Routers $\to$ Services $\to$ Repositories/Database $\to$ Core ML).
- Define comprehensive Pydantic v2 schemas for all request payloads, query parameters, and JSON responses.
- Implement streaming and multipart upload handlers for plant leaf images with size and MIME-type validation.
- Orchestrate inference calls across the ML model, CV preprocessing, and SQLite database persistence.
- Provide standardized, structured HTTP error responses (RFC 7807 problem details or clean JSON error envelopes).
- Maintain API documentation via FastAPI's interactive Swagger UI (`/docs`) and ReDoc (`/redoc`).

---

## 2. When to Use This Skill
Activate this skill whenever:
- Adding or modifying REST API endpoints (`/api/v1/diagnose`, `/api/v1/severity`, `/api/v1/progression`, `/api/v1/risk`, `/api/v1/reports`).
- Creating Pydantic validation models for input data or API responses.
- Integrating PyTorch/OpenCV pipeline execution into backend services.
- Wiring up database transactions and repository operations within API route handlers.
- Configuring middleware (CORS, request timing, error handling).

---

## 3. Required Technical Knowledge
- **Web Framework**: FastAPI, Starlette, Uvicorn ASGI server.
- **Data Validation**: Pydantic v2 (`BaseModel`, `Field`, `validator`/`field_validator`, custom types).
- **Asynchronous Python**: `async def` vs `def` (running blocking CPU/GPU image inference in `starlette.concurrency.run_in_threadpool` to prevent blocking the event loop).
- **File Handling**: `fastapi.UploadFile`, `shutil`, `tempfile`, buffer streaming.
- **Architecture**: Clean modular monolith, Dependency Injection (`fastapi.Depends`).

---

## 4. Step-by-Step Workflow

```
[HTTP Request / Image Upload]
             │
             ▼
1. Route Handler Validation (Pydantic schema / UploadFile header & size check)
             │
             ▼
2. Dependency Injection (DB Session, Loaded Model Pipeline)
             │
             ▼
3. Threadpool Offloading (Run CPU-heavy CV/PyTorch in threadpool)
             │
             ▼
4. Service Layer Execution (Vision Preprocessing -> Inference -> Severity -> Risk)
             │
             ▼
5. Database Transaction (Persist inspection record & diagnosis via SQLAlchemy)
             │
             ▼
6. Response Serialization (Pydantic Out Schema -> JSON HTTP 200/201)
```

### Detailed Execution Steps:
1. **Endpoint Definition**: Define explicit routers organized by domain under `app/api/v1/`:
   - `diagnosis.py`: `/api/v1/diagnose` (accepts image, returns disease, confidence, Grad-CAM).
   - `severity.py`: `/api/v1/severity` (accepts image + disease, returns Low/Med/High & ratio).
   - `progression.py`: `/api/v1/progression` (tracks plant ID history, returns delta & trend).
   - `risk.py`: `/api/v1/risk` (accepts weather params, returns disease risk rating).
   - `reports.py`: `/api/v1/reports` (geodisease aggregation & expert feedback).
2. **Schema Design**: Every endpoint must have typed request/response models. Response models must include explicit fields for warnings, uncertainty flags, and execution metadata.
3. **Async / Sync Decoupling**: Because PyTorch and OpenCV are CPU/GPU-bound synchronous operations, execute them using `await run_in_threadpool(inference_service.predict, file_bytes)` so the FastAPI async loop remains non-blocking.
4. **Exception Handling**: Implement global `@app.exception_handler` decorators for `ValueError`, `ImageValidationError`, and `EntityNotFoundError`, returning standard status codes (400, 422, 404, 500).
5. **Database Session Management**: Use FastAPI `Depends(get_db)` yielding an isolated SQLAlchemy session per request with automatic commit/rollback.

---

## 5. Project-Specific Architecture Rules
- **Approved Stack**: FastAPI, Uvicorn, Pydantic v2, Python standard library.
- **Modular Monolith**: Maintain all code in a single modular application. Strictly forbid microservice fragmentation, external message queues (Kafka/RabbitMQ), or Redis caches for the initial architecture.
- **Stateless Services**: Services must not hold mutable state across requests; all persistence must route through SQLite via SQLAlchemy.
- **Windows 11 Compatibility**: Ensure file paths and temporary file handlers use `pathlib.Path` and Windows-compatible file locking semantics (e.g., closing temporary files before re-opening).

---

## 6. Input and Output Expectations
- **Inputs**: HTTP JSON payloads, multipart form data containing image files (`image/jpeg`, `image/png`).
- **Outputs**:
  - Typed JSON response with status codes ($200$ OK, $201$ Created, $400$ Bad Request, $422$ Unprocessable Entity).
  - Clean error envelopes: `{"error": true, "code": "INVALID_IMAGE", "message": "...", "details": {}}`.

---

## 7. Quality Checklist
- [ ] All endpoints have explicit `response_model` declarations.
- [ ] Uploaded images are checked for maximum size limit ($\le 10$ MB) and valid MIME types.
- [ ] Heavy inference operations run via threadpool, avoiding event loop starvation.
- [ ] Database sessions are reliably closed after request lifecycle completion.
- [ ] Automated tests using FastAPI `TestClient` pass without requiring a live external server.

---

## 8. Common Mistakes to Avoid
- **Blocking the Async Loop**: Calling heavy PyTorch forward passes directly inside an `async def` route without threadpool delegation blocks all other concurrent requests.
- **Unvalidated File Uploads**: Accepting arbitrary uploaded files without checking magic bytes or extensions exposes the server to invalid execution.
- **Leaking Internal Stack Traces**: Returning raw Python tracebacks to client consumers in production error responses.
- **Scattered Business Logic**: Placing image processing or database query code directly inside route handlers rather than delegating to the service layer.

---

## 9. Testing and Validation Requirements
- Unit and integration tests written with `pytest` and `httpx.AsyncClient` or `starlette.testclient.TestClient`.
- Verify `/docs` endpoint renders OpenAPI documentation accurately without schema errors.
- Test error handlers: upload an empty text file with `.jpg` extension and verify a clean 400 response is returned.

---

## 10. Collaboration and Handoff Requirements
- **Handoff to Frontend (Streamlit)**: Provide consistent API endpoints, clear Pydantic JSON contracts, and local base URL configuration (`http://localhost:8000/api/v1`).
- **Handoff to QA Engineer**: Deliver OpenAPI schema export (`openapi.json`) for automated contract and endpoint test generation.

