"""
CROPCARE AI - Application Entrypoint
Module: app.main

FastAPI REST service orchestrating:
- MobileNetV3-Small plant disease diagnosis
- Grad-CAM visual attention mapping
- Foliar disease severity surface area estimation
- SQLite diagnostic history persistence
- OpenAPI / Swagger documentation (/docs)
"""

import sys
from pathlib import Path
from contextlib import asynccontextmanager

# Ensure project root is in sys.path
project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from app.core.config import settings
from app.api.endpoints import router as api_router
from app.api.plant_endpoints import router as plant_router
from app.api.environmental_endpoints import router as environmental_router
from app.api.geospatial_endpoints import router as geospatial_router, auth_router
from app.api.auth_endpoints import farmer_auth_router
from app.api.farm_endpoints import farm_router
from app.api.assistant_endpoints import assistant_router
from app.services.model_service import model_service
from app.database.session import Base, engine, _DB_PATH
from app.database.migration import apply_migrations


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Application lifespan context manager:
    - Creates and migrates all SQLAlchemy ORM tables idempotently with verified backup.
    - Loads the trained MobileNetV3-Small model checkpoint once at startup.
    - Gracefully handles shutdown and memory release.
    """
    print("[CROPCARE AI] Starting application lifecycle...")

    # 0. Validate startup authentication & CORS security configuration (fail-fast in production)
    settings.validate_startup_security()

    # 1. Apply verified database schema migrations (idempotent — safe to call every startup)
    try:
        apply_migrations(engine, _DB_PATH)
        print("[CROPCARE AI] Database schema verified and active (SQLite WAL).")
    except Exception as db_err:
        print(f"[CROPCARE AI WARNING] Database initialization failed: {db_err}")

    # 2. Check required ML/RAG asset availability (safe diagnostics, no secrets)
    from app.core.asset_verifier import check_asset_readiness, resolve_asset_paths
    readiness = check_asset_readiness()
    if not readiness["required_assets_ready"]:
        print(f"[CROPCARE AI WARNING] Missing required assets: {readiness['missing_assets']}")

    # 3. Load ML model checkpoint from configurable path
    try:
        model_service.load_model(resolve_asset_paths()["model_checkpoint"])
    except Exception as e:
        print(f"[CROPCARE AI WARNING] Failed to load model at startup: {e}")

    yield

    print("[CROPCARE AI] Shutting down application...")


app = FastAPI(
    title=settings.PROJECT_NAME,
    description=(
        "AI-powered tomato foliar disease diagnostic system providing: "
        "1) 5-class deep learning pathology classification, "
        "2) Grad-CAM visual explainability, and "
        "3) Quantitative leaf damage severity estimation."
    ),
    version=settings.VERSION,
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc"
)

# CORS middleware for frontend / client accessibility (validated trusted origins; wildcard '*' prohibited with credentials)
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.validate_cors_origins(),
    allow_credentials=settings.CORS_ALLOW_CREDENTIALS,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Static file serving for generated Grad-CAM and severity artifacts
static_path = settings.PROJECT_ROOT / "models"
if static_path.exists():
    app.mount("/static", StaticFiles(directory=str(static_path)), name="static")

# Register API routers
app.include_router(api_router)
app.include_router(plant_router)
app.include_router(environmental_router)
app.include_router(geospatial_router)
app.include_router(auth_router)
app.include_router(farmer_auth_router)
app.include_router(farm_router)
app.include_router(assistant_router)


# Global Exception Handlers returning standardized JSON error envelopes
@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException):
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "error": True,
            "code": f"HTTP_{exc.status_code}",
            "message": exc.detail,
            "details": None
        }
    )


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception):
    return JSONResponse(
        status_code=500,
        content={
            "error": True,
            "code": "INTERNAL_SERVER_ERROR",
            "message": "An unexpected internal server error occurred.",
            "details": str(exc) if settings.DEBUG else None
        }
    )


@app.get("/", tags=["System"])
def read_root() -> dict[str, str]:
    """Root health and status endpoint."""
    return {
        "project": settings.PROJECT_NAME,
        "status": "ready",
        "version": settings.VERSION,
        "docs_url": "/docs",
        "health_url": f"{settings.API_PREFIX}/health",
        "classes_url": f"{settings.API_PREFIX}/classes",
        "predict_url": f"{settings.API_PREFIX}/predict",
        "history_url": f"{settings.API_PREFIX}/history",
        "plants_url": f"{settings.API_PREFIX}/plants",
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app.main:app", host="127.0.0.1", port=8000, reload=True)
