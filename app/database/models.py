"""
CROPCARE AI - Database ORM Models
Module: app.database.models

Defines SQLAlchemy ORM models:
1. Plant: Monitored plant specimen registered for longitudinal health tracking.
2. DiagnosticRecord: Individual multi-modal foliar diagnosis (MobileNetV3 + Grad-CAM + Severity).
3. ProgressionEvaluation: Comparative progression assessment between two observations of the same plant.

All models inherit from declarative Base configured in app.database.session.
"""

from datetime import datetime, timezone
from sqlalchemy import (
    Column,
    Integer,
    String,
    Float,
    Boolean,
    DateTime,
    Date,
    Text,
    ForeignKey,
    CheckConstraint,
)
from sqlalchemy.orm import relationship
from app.database.session import Base


class Plant(Base):
    """
    SQLAlchemy ORM model for a registered tomato plant specimen.
    Table: plants
    """
    __tablename__ = "plants"

    id = Column(Integer, primary_key=True, autoincrement=True, index=True)
    plant_id = Column(
        String(36),
        unique=True,
        nullable=False,
        index=True,
        comment="Unique identifier for the registered plant specimen (e.g. PLANT-2026-XXXX or UUID)",
    )
    cultivar = Column(
        String(60),
        nullable=False,
        default="Tomato (General)",
        comment="Tomato variety or cultivar (e.g. 'Roma VF', 'Cherry')",
    )
    planting_date = Column(
        Date,
        nullable=True,
        comment="Field, greenhouse, or pot planting date",
    )
    location_tag = Column(
        String(60),
        nullable=True,
        comment="Field plot, bed, greenhouse, or pot identifier (e.g. 'Plot-3B')",
    )
    notes = Column(
        Text,
        nullable=True,
        comment="Agronomic baseline notes, soil type, and grower observations",
    )
    status = Column(
        String(20),
        nullable=False,
        default="Active",
        comment="Plant lifecycle status ('Active', 'Harvested', 'Archived')",
    )
    # Location & Environmental Consent (Phase 7 Stage 7.2)
    lat_approx = Column(
        Float,
        nullable=True,
        comment="Approximate latitude rounded to 2 decimal places (~1.1 km)",
    )
    lon_approx = Column(
        Float,
        nullable=True,
        comment="Approximate longitude rounded to 2 decimal places (~1.1 km)",
    )
    location_consent = Column(
        Boolean,
        nullable=False,
        default=False,
        comment="Explicit user consent to store approximate coordinates and query Open-Meteo",
    )
    created_at = Column(
        DateTime,
        nullable=False,
        default=lambda: datetime.now(timezone.utc).replace(tzinfo=None),
        comment="UTC timestamp when the plant was registered",
    )
    updated_at = Column(
        DateTime,
        nullable=False,
        default=lambda: datetime.now(timezone.utc).replace(tzinfo=None),
        onupdate=lambda: datetime.now(timezone.utc).replace(tzinfo=None),
        comment="UTC timestamp of last profile modification",
    )

    # Relationships
    diagnostic_records = relationship(
        "DiagnosticRecord",
        back_populates="plant",
        cascade="all, delete-orphan",
        order_by="DiagnosticRecord.created_at",
    )
    progression_evaluations = relationship(
        "ProgressionEvaluation",
        back_populates="plant",
        cascade="all, delete-orphan",
        order_by="ProgressionEvaluation.created_at",
    )
    environmental_observations = relationship(
        "HourlyEnvironmentalObservation",
        back_populates="plant",
        cascade="all, delete-orphan",
        order_by="HourlyEnvironmentalObservation.observed_at",
    )
    environmental_assessments = relationship(
        "EnvironmentalAssessment",
        back_populates="plant",
        cascade="all, delete-orphan",
        order_by="EnvironmentalAssessment.assessed_at",
    )

    def __repr__(self) -> str:
        return f"<Plant id={self.id} plant_id={self.plant_id!r} cultivar={self.cultivar!r}>"


class DiagnosticRecord(Base):
    """
    SQLAlchemy ORM model for a single CROPCARE AI prediction result.
    Table: diagnostic_records
    """
    __tablename__ = "diagnostic_records"

    # Primary Key
    id = Column(Integer, primary_key=True, autoincrement=True, index=True)

    # Prediction Identity
    prediction_id = Column(
        String(36),
        unique=True,
        nullable=False,
        index=True,
        comment="UUID4 string uniquely identifying this diagnosis request",
    )

    # Plant Specimen Linkage (Nullable for backward-compatibility with unlinked diagnoses)
    plant_id = Column(
        String(36),
        ForeignKey("plants.plant_id", ondelete="SET NULL"),
        nullable=True,
        index=True,
        comment="Optional reference to registered Plant specimen. NULL for ad-hoc unlinked queries",
    )

    # Stage 3B Farmer & Farm Hierarchy Linkage (Nullable for historical & Guest Mode compatibility; ON DELETE RESTRICT)
    user_id = Column(
        String(36),
        ForeignKey("users.user_id", ondelete="RESTRICT"),
        nullable=True,
        index=True,
        comment="Optional owner farmer user_id. NULL for historical/Guest Mode records",
    )
    farm_id = Column(
        String(36),
        ForeignKey("farms.farm_id", ondelete="RESTRICT"),
        nullable=True,
        index=True,
        comment="Optional farm_id. NULL for historical/Guest Mode records",
    )
    plot_id = Column(
        String(36),
        ForeignKey("plots.plot_id", ondelete="RESTRICT"),
        nullable=True,
        comment="Optional plot_id. NULL for historical/Guest Mode records",
    )
    crop_id = Column(
        String(36),
        ForeignKey("crop_batches.crop_id", ondelete="RESTRICT"),
        nullable=True,
        comment="Optional crop_id. NULL for historical/Guest Mode records",
    )

    # Timestamp
    created_at = Column(
        DateTime,
        nullable=False,
        default=lambda: datetime.now(timezone.utc).replace(tzinfo=None),
        index=True,
        comment="UTC wall-clock timestamp when the prediction was created",
    )

    # Classification Output
    predicted_class = Column(
        String(60),
        nullable=False,
        comment="Top predicted disease class label (e.g. 'tomato_early_blight')",
    )
    confidence = Column(
        Float,
        nullable=False,
        comment="Softmax confidence probability for the predicted class (0.0–1.0)",
    )
    classification_status = Column(
        String(20),
        nullable=False,
        comment="Classification pipeline status flag (always 'SUCCESS' for persisted records)",
    )
    condition = Column(
        String(20),
        nullable=False,
        comment="Broad plant condition ('Healthy' or 'Diseased')",
    )

    # Severity Estimation
    severity_percentage = Column(
        Float,
        nullable=True,
        comment="Provisional visible lesion area percentage (0.0–100.0); NULL for healthy/invalid",
    )
    severity_tier = Column(
        String(10),
        nullable=True,
        comment="Provisional severity tier ('Low', 'Medium', 'High'); NULL for healthy/invalid",
    )
    segmentation_quality_status = Column(
        String(100),
        nullable=False,
        comment="Leaf segmentation quality check result ('PASSED', 'HEALTHY_NON_DISEASED', or failure code)",
    )
    is_provisional_threshold = Column(
        Boolean,
        nullable=False,
        default=True,
        comment="Always True — severity thresholds are prototype values requiring agronomic validation",
    )

    # Performance
    processing_time_ms = Column(
        Float,
        nullable=False,
        comment="End-to-end pipeline latency in milliseconds",
    )

    # Visualizations
    gradcam_visualization = Column(
        String(255),
        nullable=True,
        comment="Relative URI to saved 3-panel Grad-CAM figure",
    )
    severity_visualization = Column(
        String(255),
        nullable=True,
        comment="Relative URI to saved 4-panel severity analysis figure",
    )

    # Image Capture Metadata (for longitudinal capture comparability)
    leaf_image_path = Column(
        String(255),
        nullable=True,
        comment="Relative URI to standardized leaf capture image if consent provided",
    )
    laplacian_variance = Column(
        Float,
        nullable=True,
        comment="Focus sharpness measure sigma^2(nabla^2 I_gray)",
    )
    lab_histogram_json = Column(
        Text,
        nullable=True,
        comment="JSON-serialized 32-bin normalized L* channel histogram vector",
    )
    leaf_aspect_ratio = Column(
        Float,
        nullable=True,
        comment="Leaf contour bounding-box aspect ratio",
    )
    is_consent_stored = Column(
        Boolean,
        nullable=False,
        default=False,
        comment="Whether user gave consent to persist standardized leaf photograph",
    )

    # ── Phase 8 Expert Verification Fields (Stage 8.1) ─────────────────────
    # Added via ALTER TABLE in migration.py for existing databases.
    # Declared here so the ORM reflects the full column set after migration.
    verification_status = Column(
        String(20),
        nullable=False,
        default="UNVERIFIED",
        comment=(
            "Expert verification state: 'UNVERIFIED' (default after AI inference), "
            "'EXPERT_VERIFIED' (confirmed by agronomist), "
            "'EXPERT_REVISED' (AI class corrected by agronomist), "
            "'REJECTED' (image disqualified — not suitable for diagnosis)"
        ),
    )
    verified_class = Column(
        String(60),
        nullable=True,
        comment=(
            "Disease class confirmed or corrected by the certifying agronomist. "
            "NULL until an expert verification action is taken."
        ),
    )
    verified_by = Column(
        String(60),
        nullable=True,
        comment="Identifier or username of the certifying agronomist or extension officer. NULL until verified.",
    )
    verified_at = Column(
        DateTime,
        nullable=True,
        comment="UTC timestamp of the most recent expert audit action. NULL until verified.",
    )
    expert_notes = Column(
        Text,
        nullable=True,
        comment=(
            "Field observations, laboratory culture confirmation notes, or rationale for "
            "revision or rejection provided by the auditing expert."
        ),
    )

    # Relationship
    plant = relationship("Plant", back_populates="diagnostic_records")

    def __repr__(self) -> str:
        return (
            f"<DiagnosticRecord id={self.id} prediction_id={self.prediction_id!r} "
            f"plant_id={self.plant_id!r} class={self.predicted_class!r} "
            f"confidence={self.confidence:.4f} verification={self.verification_status!r}>"
        )


class ProgressionEvaluation(Base):
    """
    SQLAlchemy ORM model for comparative progression evaluation across two observations of the same plant.
    Table: progression_evaluations
    """
    __tablename__ = "progression_evaluations"

    id = Column(Integer, primary_key=True, autoincrement=True, index=True)

    evaluation_id = Column(
        String(36),
        unique=True,
        nullable=False,
        index=True,
        comment="Unique identifier for this progression comparison result",
    )

    current_prediction_id = Column(
        String(36),
        ForeignKey("diagnostic_records.prediction_id", ondelete="CASCADE"),
        nullable=False,
        index=True,
        comment="Prediction UUID of the current follow-up observation",
    )

    baseline_prediction_id = Column(
        String(36),
        ForeignKey("diagnostic_records.prediction_id", ondelete="CASCADE"),
        nullable=False,
        index=True,
        comment="Prediction UUID of the earlier baseline or reference observation",
    )

    plant_id = Column(
        String(36),
        ForeignKey("plants.plant_id", ondelete="CASCADE"),
        nullable=False,
        index=True,
        comment="Registered plant specimen identifier (enforces Same-Plant mandate)",
    )

    elapsed_days = Column(
        Float,
        nullable=False,
        comment="Elapsed wall-clock time in decimal days between observations",
    )

    delta_severity_percentage = Column(
        Float,
        nullable=True,
        comment="Delta S = S_current - S_baseline (percentage points); NULL if non-comparable",
    )

    daily_progression_rate = Column(
        Float,
        nullable=True,
        comment="Delta S / Delta t in percentage points per day",
    )

    progression_status = Column(
        String(80),
        nullable=False,
        comment="Scientifically cautious trajectory status string",
    )

    capture_reliability_score = Column(
        Float,
        nullable=False,
        comment="Provisional capture-comparability score in [0.0, 1.0]",
    )

    is_comparable = Column(
        Boolean,
        nullable=False,
        comment="True if capture comparability score meets or exceeds provisional threshold",
    )

    condition_warnings = Column(
        Text,
        nullable=False,
        default="[]",
        comment="JSON-serialized list of capture condition divergence alerts",
    )

    created_at = Column(
        DateTime,
        nullable=False,
        default=lambda: datetime.now(timezone.utc).replace(tzinfo=None),
        comment="UTC timestamp when this progression evaluation was computed",
    )

    # Relationship
    plant = relationship("Plant", back_populates="progression_evaluations")

    __table_args__ = (
        CheckConstraint(
            "current_prediction_id != baseline_prediction_id",
            name="check_different_observations",
        ),
    )

    def __repr__(self) -> str:
        return (
            f"<ProgressionEvaluation id={self.id} plant_id={self.plant_id!r} "
            f"status={self.progression_status!r} score={self.capture_reliability_score:.2f}>"
        )
