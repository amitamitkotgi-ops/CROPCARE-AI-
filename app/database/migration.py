"""
CROPCARE AI - Database Migration & Safety Engine
Module: app.database.migration

Provides:
- Pre-migration backup with WAL-safe SQLite Online Backup API verification
- Idempotent schema evolution adding new tables and nullable columns
- Capture of pre-migration table row counts and post-migration count assertions
- Integrity and foreign key verification (PRAGMA integrity_check, PRAGMA foreign_key_check)
- Transactional DDL execution
- Clean rollback recovering from point-in-time verified backup
"""

import sqlite3
import time
import logging
from pathlib import Path
from typing import Tuple, Dict

from sqlalchemy import text, inspect
from sqlalchemy.engine import Engine

from app.database.session import Base
from app.database.models import Plant, DiagnosticRecord, ProgressionEvaluation
from app.database.environmental_models import (
    HourlyEnvironmentalObservation,
    EnvironmentalAssessment,
    AssessmentObservationItem,
)
from app.database.geodisease_models import DiagnosisVerificationLog  # noqa: F401 — registers table on Base
from app.database.auth_models import User, OTPChallenge, Farm, Plot, CropBatch  # noqa: F401 — registers Stage 3B tables on Base

logger = logging.getLogger(__name__)


def create_verified_backup(db_path: Path) -> Path:
    """
    Creates a verified, timestamped point-in-time backup copy of the SQLite database.
    Uses SQLite Online Backup API (sqlite3.backup) to guarantee clean, consistent snapshots
    even when WAL mode is active and concurrent readers/writers exist.
    Verifies that the backup file exists, is non-empty, and passes PRAGMA integrity_check.
    """
    if not db_path.exists():
        raise FileNotFoundError(f"Database file not found: {db_path}")

    backup_path = db_path.parent / f"{db_path.name}.backup_{int(time.time())}.db"

    # Use SQLite Online Backup API for clean, WAL-safe snapshot
    src_conn = sqlite3.connect(str(db_path))
    dst_conn = sqlite3.connect(str(backup_path))
    try:
        src_conn.backup(dst_conn)
    finally:
        dst_conn.close()
        src_conn.close()

    if not backup_path.exists() or backup_path.stat().st_size == 0:
        raise RuntimeError(f"Backup creation failed or resulted in 0 bytes: {backup_path}")

    conn = sqlite3.connect(str(backup_path))
    try:
        cur = conn.cursor()
        cur.execute("PRAGMA integrity_check;")
        res = cur.fetchone()[0]
        if res != "ok":
            raise RuntimeError(f"Backup integrity check failed with: {res}")
    finally:
        conn.close()

    logger.info("[Migration] Verified database backup created at %s", backup_path.name)
    return backup_path


def apply_migrations(engine: Engine, db_path: Path) -> Tuple[bool, str]:
    """
    Applies schema migrations idempotently:
    1. Captures pre-migration row counts for existing tables.
    2. Creates verified backup of current DB file via SQLite Online Backup API.
    3. Creates new tables (plants, progression_evaluations, environmental_observations,
       environmental_assessments, assessment_observation_items) via Base.metadata.create_all.
    4. Adds missing nullable columns to diagnostic_records and plants if absent.
    5. Verifies post-migration row counts match pre-migration counts.
    6. Verifies SQLite integrity (PRAGMA integrity_check) and foreign keys (PRAGMA foreign_key_check).
    7. On error: Rolls back transaction, disposes engine, and restores from backup.

    Returns:
        (success: bool, message: str)
    """
    if not db_path.exists():
        # New database file will be created by create_all
        Base.metadata.create_all(bind=engine)
        return True, "Initialized fresh database schema."

    # 1. Ensure verified backup is created and verified BEFORE any schema modifications
    backup_path = create_verified_backup(db_path)

    # 2. Strict pre-migration inspection and row count collection
    # If pre-migration row counts cannot be collected, abort immediately before modifying the database.
    pre_counts: Dict[str, int] = {}
    with engine.connect() as conn:
        inspector = inspect(engine)
        existing_tables = set(inspector.get_table_names())

        expected_known_tables = ["diagnostic_records", "plants", "progression_evaluations"]
        for tname in expected_known_tables:
            if tname in existing_tables:
                try:
                    cnt = conn.execute(text(f"SELECT COUNT(*) FROM {tname};")).scalar()
                    if cnt is None:
                        raise RuntimeError(f"Unable to read row count for table '{tname}'")
                    pre_counts[tname] = cnt
                except Exception as e:
                    logger.error("[Migration] Pre-migration count collection failed for '%s': %s", tname, e)
                    raise RuntimeError(
                        f"Aborting migration: Failed to capture pre-migration row count for '{tname}': {e}"
                    ) from e

    try:
        # 3. Ensure all ORM tables exist (idempotent: skips existing tables)
        Base.metadata.create_all(bind=engine)

        # 4. Alter existing tables to add missing columns idempotently
        with engine.connect() as conn:
            inspector = inspect(engine)
            table_names = inspector.get_table_names()

            # 4a. diagnostic_records alterations (Phase 6 fields)
            if "diagnostic_records" in table_names:
                existing_diag_cols = {col["name"] for col in inspector.get_columns("diagnostic_records")}
                diag_alterations = [
                    ("plant_id", "VARCHAR(36) REFERENCES plants(plant_id) ON DELETE SET NULL"),
                    ("leaf_image_path", "VARCHAR(255)"),
                    ("laplacian_variance", "FLOAT"),
                    ("lab_histogram_json", "TEXT"),
                    ("leaf_aspect_ratio", "FLOAT"),
                    ("is_consent_stored", "BOOLEAN DEFAULT 0"),
                ]
                for col_name, col_type in diag_alterations:
                    if col_name not in existing_diag_cols:
                        logger.info("[Migration] Adding column %s to diagnostic_records", col_name)
                        conn.execute(text(f"ALTER TABLE diagnostic_records ADD COLUMN {col_name} {col_type};"))

                # Create composite index if not present
                try:
                    conn.execute(text(
                        "CREATE INDEX IF NOT EXISTS idx_diag_plant_created ON diagnostic_records(plant_id, created_at);"
                    ))
                except Exception as idx_err:
                    logger.warning("[Migration] Index creation note (diagnostic_records): %s", idx_err)

            # 4b. plants alterations (Phase 7 Stage 7.2 location & consent fields)
            if "plants" in table_names:
                existing_plant_cols = {col["name"] for col in inspector.get_columns("plants")}
                plant_alterations = [
                    ("lat_approx", "FLOAT"),
                    ("lon_approx", "FLOAT"),
                    ("location_consent", "BOOLEAN NOT NULL DEFAULT 0"),
                ]
                for col_name, col_type in plant_alterations:
                    if col_name not in existing_plant_cols:
                        logger.info("[Migration] Adding column %s to plants", col_name)
                        conn.execute(text(f"ALTER TABLE plants ADD COLUMN {col_name} {col_type};"))

            # 4c. diagnostic_records alterations (Phase 8 Stage 8.1 expert verification fields)
            if "diagnostic_records" in table_names:
                existing_diag_cols = {col["name"] for col in inspector.get_columns("diagnostic_records")}
                phase8_diag_alterations = [
                    ("verification_status", "VARCHAR(20) NOT NULL DEFAULT 'UNVERIFIED'"),
                    ("verified_class", "VARCHAR(60)"),
                    ("verified_by", "VARCHAR(60)"),
                    ("verified_at", "DATETIME"),
                    ("expert_notes", "TEXT"),
                ]
                for col_name, col_type in phase8_diag_alterations:
                    if col_name not in existing_diag_cols:
                        logger.info("[Migration] Adding Phase 8 column %s to diagnostic_records", col_name)
                        conn.execute(text(f"ALTER TABLE diagnostic_records ADD COLUMN {col_name} {col_type};"))

                # Phase 8 geospatial performance indexes on diagnostic_records
                try:
                    conn.execute(text(
                        "CREATE INDEX IF NOT EXISTS idx_diag_verification "
                        "ON diagnostic_records(verification_status, created_at);"
                    ))
                    conn.execute(text(
                        "CREATE INDEX IF NOT EXISTS idx_diag_plant_class "
                        "ON diagnostic_records(plant_id, predicted_class);"
                    ))
                except Exception as idx_err:
                    logger.warning("[Migration] Index creation note (diagnostic_records Phase 8): %s", idx_err)

            # 4d. plants — Phase 8 consent+coords composite index for geospatial queries
            if "plants" in table_names:
                try:
                    conn.execute(text(
                        "CREATE INDEX IF NOT EXISTS idx_plants_consent_coords "
                        "ON plants(location_consent, lat_approx, lon_approx);"
                    ))
                except Exception as idx_err:
                    logger.warning("[Migration] Index creation note (plants Phase 8): %s", idx_err)

            # 4e. diagnosis_verification_logs — composite index for audit history queries
            if "diagnosis_verification_logs" in table_names:
                try:
                    conn.execute(text(
                        "CREATE INDEX IF NOT EXISTS idx_verif_log_prediction_time "
                        "ON diagnosis_verification_logs(prediction_id, created_at);"
                    ))
                except Exception as idx_err:
                    logger.warning("[Migration] Index creation note (diagnosis_verification_logs): %s", idx_err)

            conn.commit()

        # 5. Post-migration verification: assert row counts and integrity
        with engine.connect() as conn:
            # 5a. Assert pre-migration records are completely preserved
            for tname, pre_cnt in pre_counts.items():
                post_cnt = conn.execute(text(f"SELECT COUNT(*) FROM {tname};")).scalar()
                if post_cnt != pre_cnt:
                    raise RuntimeError(
                        f"Post-migration row count mismatch for {tname}: "
                        f"expected {pre_cnt}, got {post_cnt}"
                    )

            # 5b. SQLite integrity check
            int_check = conn.execute(text("PRAGMA integrity_check;")).scalar()
            if int_check != "ok":
                raise RuntimeError(f"Post-migration PRAGMA integrity_check failed: {int_check}")

            # 5c. Foreign key integrity check
            fk_violations = conn.execute(text("PRAGMA foreign_key_check;")).fetchall()
            if fk_violations:
                raise RuntimeError(f"Post-migration foreign key violations detected: {fk_violations}")

        logger.info("[Migration] Successfully applied migrations to %s", db_path.name)
        return True, f"Migrations applied successfully. Backup: {backup_path.name}"

    except Exception as e:
        logger.error("[Migration] Migration failed: %s. Initiating rollback...", e)
        # Safe rollback: dispose engine connections before file restoration
        engine.dispose()
        # Restore cleanly using SQLite Online Backup API
        src_conn = sqlite3.connect(str(backup_path))
        dst_conn = sqlite3.connect(str(db_path))
        try:
            src_conn.backup(dst_conn)
        finally:
            dst_conn.close()
            src_conn.close()
        logger.info("[Migration] Restored database from backup %s", backup_path.name)
        raise RuntimeError(f"Database migration failed and was rolled back from backup: {e}") from e
