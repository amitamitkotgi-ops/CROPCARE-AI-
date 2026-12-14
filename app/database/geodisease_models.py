"""
CROPCARE AI - Geodisease Intelligence ORM Models
Module: app.database.geodisease_models

Defines SQLAlchemy ORM models for Phase 8 Geodisease Intelligence:
  DiagnosisVerificationLog — append-only immutable expert audit history table.

The five expert verification fields added to DiagnosticRecord
(verification_status, verified_class, verified_by, verified_at, expert_notes)
are added via ALTER TABLE in migration.py and declared on the DiagnosticRecord
ORM class in models.py.

All models inherit from declarative Base configured in app.database.session.

Architecture v2.0 requirements met:
- Verification history is append-only (no UPDATE/DELETE paths in this table).
- Captures full state transition: previous_status -> new_status.
- Records auditor identity and role at time of action.
- Provides complete temporal ordering via created_at index.
"""

from datetime import datetime, timezone
from sqlalchemy import (
    Column,
    Integer,
    String,
    DateTime,
    Text,
    ForeignKey,
    CheckConstraint,
    Index,
)
from app.database.session import Base


def _utc_now() -> datetime:
    """Returns naive UTC datetime for database timestamp defaults."""
    return datetime.now(timezone.utc).replace(tzinfo=None)


# ---------------------------------------------------------------------------
# Valid verification status values — single source of truth
# ---------------------------------------------------------------------------
VERIFICATION_STATUS_UNVERIFIED = "UNVERIFIED"
VERIFICATION_STATUS_EXPERT_VERIFIED = "EXPERT_VERIFIED"
VERIFICATION_STATUS_EXPERT_REVISED = "EXPERT_REVISED"
VERIFICATION_STATUS_REJECTED = "REJECTED"

VALID_VERIFICATION_STATUSES = {
    VERIFICATION_STATUS_UNVERIFIED,
    VERIFICATION_STATUS_EXPERT_VERIFIED,
    VERIFICATION_STATUS_EXPERT_REVISED,
    VERIFICATION_STATUS_REJECTED,
}

# Valid action types for audit log entries
AUDIT_ACTION_INITIAL_VERIFICATION = "INITIAL_VERIFICATION"
AUDIT_ACTION_REVISION = "REVISION"
AUDIT_ACTION_REJECTION = "REJECTION"

VALID_AUDIT_ACTIONS = {
    AUDIT_ACTION_INITIAL_VERIFICATION,
    AUDIT_ACTION_REVISION,
    AUDIT_ACTION_REJECTION,
}

# Expert roles permitted to perform verification actions
EXPERT_ROLES = {"EXPERT_AGRONOMIST", "EXTENSION_OFFICER", "SYSTEM_ADMIN"}


class DiagnosisVerificationLog(Base):
    """
    SQLAlchemy ORM model for the immutable expert verification audit log.
    Table: diagnosis_verification_logs

    Architecture v2.0 — Immutable Audit Trail requirements:
    - Every change to a DiagnosticRecord's verification_status appends ONE row here.
    - Rows are NEVER updated or deleted (append-only by convention and application logic).
    - Together with the denormalized current state on DiagnosticRecord, this provides
      complete historical provenance of expert review decisions.

    Deletion behaviour:
    - ondelete="CASCADE" on prediction_id: if a DiagnosticRecord is fully deleted, its
      log history is also removed (the prediction no longer exists in the system).
    """

    __tablename__ = "diagnosis_verification_logs"

    # ── Primary Key ────────────────────────────────────────────────────────
    id = Column(
        Integer,
        primary_key=True,
        autoincrement=True,
        index=True,
        comment="Auto-increment integer primary key",
    )

    # ── Unique log entry identifier ────────────────────────────────────────
    log_id = Column(
        String(36),
        unique=True,
        nullable=False,
        index=True,
        comment="UUID4 uniquely identifying this immutable audit log entry",
    )

    # ── Reference to the audited diagnosis ────────────────────────────────
    prediction_id = Column(
        String(36),
        ForeignKey("diagnostic_records.prediction_id", ondelete="CASCADE"),
        nullable=False,
        index=True,
        comment=(
            "UUID of the DiagnosticRecord being audited. "
            "CASCADE deletion: if the prediction record is removed, its audit history is also removed."
        ),
    )

    # ── State transition fields ────────────────────────────────────────────
    previous_status = Column(
        String(20),
        nullable=False,
        comment=(
            "Verification status before this audit action "
            "('UNVERIFIED', 'EXPERT_VERIFIED', 'EXPERT_REVISED', 'REJECTED')"
        ),
    )
    new_status = Column(
        String(20),
        nullable=False,
        comment=(
            "Verification status assigned by this audit action "
            "('EXPERT_VERIFIED', 'EXPERT_REVISED', 'REJECTED')"
        ),
    )

    # ── Disease class fields ───────────────────────────────────────────────
    previous_class = Column(
        String(60),
        nullable=False,
        comment="Predicted disease class label before this audit action",
    )
    verified_class = Column(
        String(60),
        nullable=False,
        comment=(
            "Disease class confirmed or corrected by the auditor. "
            "Equals previous_class when EXPERT_VERIFIED with no correction."
        ),
    )

    # ── Auditor identity ───────────────────────────────────────────────────
    auditor_id = Column(
        String(60),
        nullable=False,
        comment="Unique identifier or username of the auditing agronomist or officer",
    )
    auditor_role = Column(
        String(40),
        nullable=False,
        comment=(
            "Role of the auditor at the time of action "
            "('EXPERT_AGRONOMIST', 'EXTENSION_OFFICER', 'SYSTEM_ADMIN')"
        ),
    )

    # ── Supplementary clinical notes ──────────────────────────────────────
    expert_notes = Column(
        Text,
        nullable=True,
        comment=(
            "Optional field observations, laboratory culture confirmation notes, "
            "or rationale for revision or rejection"
        ),
    )

    # ── Action type classification ─────────────────────────────────────────
    action_type = Column(
        String(30),
        nullable=False,
        comment=(
            "Classification of the audit action: "
            "'INITIAL_VERIFICATION', 'REVISION', or 'REJECTION'"
        ),
    )

    # ── Immutable timestamp ────────────────────────────────────────────────
    created_at = Column(
        DateTime,
        nullable=False,
        default=_utc_now,
        comment="UTC timestamp when this audit log entry was created (immutable)",
    )

    # ── Table-level constraints and indexes ────────────────────────────────
    __table_args__ = (
        CheckConstraint(
            "previous_status IN ('UNVERIFIED', 'EXPERT_VERIFIED', 'EXPERT_REVISED', 'REJECTED')",
            name="check_verif_log_previous_status",
        ),
        CheckConstraint(
            "new_status IN ('EXPERT_VERIFIED', 'EXPERT_REVISED', 'REJECTED')",
            name="check_verif_log_new_status",
        ),
        CheckConstraint(
            "action_type IN ('INITIAL_VERIFICATION', 'REVISION', 'REJECTION')",
            name="check_verif_log_action_type",
        ),
        CheckConstraint(
            "auditor_role IN ('EXPERT_AGRONOMIST', 'EXTENSION_OFFICER', 'SYSTEM_ADMIN')",
            name="check_verif_log_auditor_role",
        ),
        # Composite index: fast audit history retrieval for a given prediction
        Index("idx_verif_log_prediction_time", "prediction_id", "created_at"),
    )

    def __repr__(self) -> str:
        return (
            f"<DiagnosisVerificationLog id={self.id} log_id={self.log_id!r} "
            f"prediction_id={self.prediction_id!r} "
            f"{self.previous_status!r} -> {self.new_status!r} "
            f"by={self.auditor_id!r}>"
        )

