"""
CROPCARE AI - Database Session and Engine Configuration
Module: app.database.session

Configures the SQLite database engine, session factory, and declarative Base
for all SQLAlchemy ORM models. Uses a file-based SQLite database stored in the
project root directory for persistence across server restarts.

Usage:
    from app.database.session import SessionLocal, Base, engine, get_db
"""

import os
from pathlib import Path
from sqlalchemy import create_engine, event
from sqlalchemy.engine import Engine
from sqlalchemy.orm import sessionmaker, declarative_base

# ─────────────────────────────────────────────────────────────────────────────
# Database URL — SQLite file in project root (overridable via CROPCARE_DB_PATH)
# ─────────────────────────────────────────────────────────────────────────────
_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
_DB_PATH = Path(os.getenv("CROPCARE_DB_PATH", str(_PROJECT_ROOT / "cropcare_ai.db"))).resolve()
DATABASE_URL = f"sqlite:///{_DB_PATH.as_posix()}"

# ─────────────────────────────────────────────────────────────────────────────
# Engine
# check_same_thread=False is required for SQLite with multi-threaded FastAPI.
# echo=False disables verbose SQL query logging in production.
# ─────────────────────────────────────────────────────────────────────────────
engine = create_engine(
    DATABASE_URL,
    connect_args={"check_same_thread": False},
    echo=False,
)


@event.listens_for(Engine, "connect")
def set_sqlite_connection_pragmas(dbapi_connection, connection_record):
    """
    Enforces SQLite foreign keys, WAL mode, and busy timeout on EVERY connection.
    Required because SQLite disables foreign keys by default.
    """
    try:
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys = ON;")
        cursor.execute("PRAGMA journal_mode = WAL;")
        cursor.execute("PRAGMA busy_timeout = 5000;")
        cursor.close()
    except Exception:
        # Pass silently for in-memory or mock drivers if pragma unsupported
        pass

# ─────────────────────────────────────────────────────────────────────────────
# Session factory
# autocommit=False — transactions must be committed explicitly.
# autoflush=False  — prevents premature flushing before explicit commit.
# ─────────────────────────────────────────────────────────────────────────────
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

# ─────────────────────────────────────────────────────────────────────────────
# Declarative Base — all ORM models inherit from this
# ─────────────────────────────────────────────────────────────────────────────
Base = declarative_base()


def get_db():
    """
    FastAPI dependency that yields a SQLAlchemy database session.

    Usage in route handlers:
        from fastapi import Depends
        from app.database.session import get_db

        @router.get("/endpoint")
        def handler(db: Session = Depends(get_db)):
            ...

    Guarantees the session is closed even if an exception is raised.
    """
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

