"""
CROPCARE AI — Stage 3D.6.2 Idempotent Staging Migration
Adds farm-level location_consent, location_consent_updated_at, and ix_farms_user_location_consent.
Never automatically treats previously stored coordinates as consented.
"""

import sqlite3
from pathlib import Path


def migrate_farms_consent_columns(db_path: Path) -> dict:
    """Applies the Stage 3D.6.2 farms consent migration idempotently inside BEGIN IMMEDIATE."""
    conn = sqlite3.connect(str(db_path), isolation_level=None, timeout=15.0)
    try:
        cur = conn.cursor()
        cur.execute("PRAGMA foreign_keys=ON;")
        pre_ic = cur.execute("PRAGMA integrity_check;").fetchone()[0]
        if pre_ic != "ok":
            raise RuntimeError(f"Pre-migration integrity check failed: {pre_ic}")

        existing_cols = {row[1] for row in cur.execute("PRAGMA table_info(farms);").fetchall()}
        existing_idx = {row[1] for row in cur.execute("PRAGMA index_list(farms);").fetchall()}

        cur.execute("BEGIN IMMEDIATE;")
        added_cols = []
        if "location_consent" not in existing_cols:
            cur.execute("ALTER TABLE farms ADD COLUMN location_consent BOOLEAN NOT NULL DEFAULT 0;")
            added_cols.append("location_consent")
        if "location_consent_updated_at" not in existing_cols:
            cur.execute("ALTER TABLE farms ADD COLUMN location_consent_updated_at DATETIME NULL;")
            added_cols.append("location_consent_updated_at")
        if "ix_farms_user_location_consent" not in existing_idx:
            cur.execute(
                "CREATE INDEX IF NOT EXISTS ix_farms_user_location_consent "
                "ON farms(user_id, location_consent);"
            )
        # Physically clear unconsented coordinates without inferring consent
        cleared_rows = cur.execute(
            "UPDATE farms SET lat_approx = NULL, lon_approx = NULL "
            "WHERE location_consent = 0 AND (lat_approx IS NOT NULL OR lon_approx IS NOT NULL);"
        ).rowcount
        cur.execute("COMMIT;")

        post_ic = cur.execute("PRAGMA integrity_check;").fetchone()[0]
        post_fk = cur.execute("PRAGMA foreign_key_check;").fetchall()
        if post_ic != "ok" or post_fk:
            raise RuntimeError(f"Post-migration check failed: ic={post_ic}, fk={post_fk}")

        return {
            "added_columns": added_cols,
            "cleared_unconsented_coordinate_rows": cleared_rows,
            "integrity_check": post_ic,
            "foreign_key_violations": len(post_fk),
        }
    except Exception:
        try:
            conn.execute("ROLLBACK;")
        except Exception:
            pass
        raise
    finally:
        conn.close()
