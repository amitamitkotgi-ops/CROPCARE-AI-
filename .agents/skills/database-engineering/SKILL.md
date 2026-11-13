---
name: database-engineering
description: Responsible for SQLite database architecture, SQLAlchemy ORM modeling, relational schema design, indexes, data integrity, migrations, and audit logging for CROPCARE AI.
---

# Database Engineering Skill — CROPCARE AI

## 1. Role and Responsibilities
The **Database Engineering** skill designs and manages the persistence layer of CROPCARE AI using **SQLite** and **SQLAlchemy ORM**. It models all core agricultural entities, maintains relational integrity, optimizes queries with targeted indices, and guarantees auditability for expert validations and longitudinal plant tracking.

Key responsibilities:
- Design normalized relational schemas for plants, inspections, diagnoses, environmental logs, and expert feedback.
- Maintain declarative SQLAlchemy ORM models with strict Python type annotations.
- Define foreign key constraints with explicit cascade behaviors (`CASCADE`, `SET NULL`, `RESTRICT`).
- Implement indexing on frequent lookup fields (e.g., `plant_id`, `created_at`, `disease_label`, `district`).
- Ensure ACID transaction safety and SQLite connection concurrency configuration (enabling WAL mode).
- Provide migration and schema initialization scripts ensuring clean test and production deployments.

---

## 2. When to Use This Skill
Activate this skill whenever:
- Defining or altering database tables, columns, or relationships.
- Writing complex SQLAlchemy queries, aggregations, or history joins.
- Configuring database connection pooling, timeouts, and SQLite journal modes.
- Implementing audit history for human expert overrides and diagnostic corrections.
- Creating test database fixtures or seeding synthetic development data.

---

## 3. Required Technical Knowledge
- **Engine**: SQLite 3 (embedded in Python).
- **ORM**: SQLAlchemy (v2.0 declarative style: `Mapped`, `mapped_column`, `relationship`).
- **Concurrency Management**: SQLite Write-Ahead Logging (`PRAGMA journal_mode=WAL`), busy timeouts, foreign key pragmas (`PRAGMA foreign_keys=ON`).
- **Data Integrity**: Unique constraints, check constraints (e.g., severity percentage $\in [0.0, 100.0]$).

---

## 4. Step-by-Step Workflow

```
[Entity Requirement]
         │
         ▼
1. Relational Schema Design & Normalization (ER diagram definition)
         │
         ▼
2. SQLAlchemy 2.0 Declarative Modeling (app/db/models/*.py)
         │
         ▼
3. Constraints & Indexes (Check constraints, compound index on plant_id + timestamp)
         │
         ▼
4. Connection & Session Factory Setup (engine with WAL pragma, sessionmaker)
         │
         ▼
5. Repository / CRUD Abstraction Layer (app/db/repositories/*.py)
         │
         ▼
6. Integrity Testing & Fixture Seeding (Pytest in-memory sqlite:///:memory:)
```

### Detailed Execution Steps:
1. **Core Relational Schema**:
   - `plants`: `id` (UUID PK), `tag_code` (Unique), `crop_type`, `variety`, `location_lat`, `location_lon`, `registered_at`, `status`.
   - `inspections`: `id` (PK), `plant_id` (FK to plants), `image_path`, `captured_at`, `blur_score`, `lighting_score`, `is_reliable` (Boolean).
   - `diagnoses`: `id` (PK), `inspection_id` (FK to inspections), `disease_name`, `confidence`, `condition` (Healthy / Diseased), `severity_tier` (Low / Medium / High / Null), `lesion_percentage`, `gradcam_path`, `created_at`.
   - `environmental_logs`: `id` (PK), `inspection_id` (FK, nullable), `temperature_c`, `humidity_pct`, `rainfall_mm`, `leaf_wetness_hrs`, `risk_score`, `risk_level`, `recorded_at`.
   - `expert_feedback`: `id` (PK), `diagnosis_id` (FK), `expert_id`, `is_verified` (Boolean), `corrected_disease`, `corrected_severity`, `review_notes`, `reviewed_at`.
2. **SQLite Pragmas**:
   On engine connect, execute:
   ```python
   @event.listens_for(Engine, "connect")
   def set_sqlite_pragma(dbapi_connection, connection_record):
       cursor = dbapi_connection.cursor()
       cursor.execute("PRAGMA foreign_keys=ON")
       cursor.execute("PRAGMA journal_mode=WAL")
       cursor.close()
   ```
3. **Repository Pattern**:
   Create dedicated repositories (`PlantRepository`, `InspectionRepository`, `DiagnosisRepository`) encapsulating raw SQLAlchemy queries away from FastAPI route handlers.

---

## 5. Project-Specific Architecture Rules
- **Approved Engine**: SQLite via SQLAlchemy.
- **Prohibited Technologies**: No PostgreSQL, MySQL, MongoDB, or Redis during the initial phase. Everything must run entirely standalone on a local Windows 11 machine without Docker or server daemon dependencies.
- **File Location**: The SQLite database file must reside in `data/cropcare.db` and be excluded from Git version control via `.gitignore`.
- **Audit Immutability**: Historical diagnosis records must never be updated in-place when an expert disagrees. The original diagnosis remains unchanged, and an `expert_feedback` record is appended with the verified correction.

---

## 6. Input and Output Expectations
- **Inputs**: Python entity objects, filter query parameters (e.g., date ranges, crop types, plant IDs).
- **Outputs**:
  - Strongly typed SQLAlchemy model instances.
  - Pydantic DTO models mapped from ORM objects (`from_attributes=True`).
  - Safe, transactional commits with automatic rollback on unhandled exceptions.

---

## 7. Quality Checklist
- [ ] Foreign key constraints are explicitly enforced via `PRAGMA foreign_keys=ON`.
- [ ] SQLite WAL mode is activated to support concurrent read and write operations.
- [ ] Numeric check constraints exist on percentage columns ($0 \le S \le 100$).
- [ ] All timestamps are stored in UTC format using `datetime.timezone.utc`.
- [ ] Unit tests run against `sqlite:///:memory:` for rapid, isolated execution.

---

## 8. Common Mistakes to Avoid
- **Disabled Foreign Keys**: Forgetting that SQLite disables foreign key validation by default unless explicitly turned on per connection.
- **Database Locking ("database is locked")**: Failing to commit/close sessions in FastAPI endpoints, causing write-lock starvation.
- **Committing the `.db` File to Git**: Checking large, mutable SQLite binary files into the Git repository.
- **Direct SQL String Interpolation**: Using f-strings to build SQL queries instead of parameterized SQLAlchemy expressions, opening SQL injection vulnerabilities.

---

## 9. Testing and Validation Requirements
- Unit test database schema creation: instantiate all models in `:memory:`, verify all tables and indices exist.
- Test cascading deletes: deleting a test plant must cascade to its dependent inspections, or raise a restricted integrity error depending on policy.
- Test check constraint: inserting an inspection with lesion percentage $> 100$ or $< 0$ must raise an `IntegrityError`.

---

## 10. Collaboration and Handoff Requirements
- **Handoff to Backend Engineer**: Provide the standard `get_db` FastAPI dependency and repository helper classes.
- **Handoff to AI Reliability**: Ensure the `expert_feedback` table is structured so that only verified records can be exported for potential future retraining datasets.

