"""
CROPCARE AI — Application Entrypoint
FastAPI REST service skeleton for CROPCARE AI.
"""

from fastapi import FastAPI

app = FastAPI(
    title="CROPCARE AI",
    description="Intelligent Plant Pathology, Severity Estimation, Longitudinal Monitoring & Agricultural Advisory",
    version="0.1.0",
)


@app.get("/")
def read_root() -> dict[str, str]:
    """Root health and status endpoint."""
    return {
        "project": "CROPCARE AI",
        "status": "ready",
        "version": "0.1.0",
    }

