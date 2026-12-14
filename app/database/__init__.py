"""
CROPCARE AI - Database Package Exports
Module: app.database

Exposes all database components needed by the application:
- Base:            Declarative base class for all ORM models
- engine:          Configured SQLAlchemy engine (SQLite)
- SessionLocal:    Session factory for creating database sessions
- get_db:          FastAPI dependency that yields a database session
- DiagnosticRecord: ORM model for the diagnostic_records table
"""

from app.database.session import Base, engine, SessionLocal, get_db
from app.database.models import DiagnosticRecord, Plant, ProgressionEvaluation
from app.database.environmental_models import (
    HourlyEnvironmentalObservation,
    EnvironmentalAssessment,
    AssessmentObservationItem,
)

__all__ = [
    "Base",
    "engine",
    "SessionLocal",
    "get_db",
    "DiagnosticRecord",
    "Plant",
    "ProgressionEvaluation",
    "HourlyEnvironmentalObservation",
    "EnvironmentalAssessment",
    "AssessmentObservationItem",
]
