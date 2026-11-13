---
name: project-coordination
description: Responsible for HackVally 2026 phase tracking, cross-functional team responsibilities, task handoffs, milestone verification, integration schedules, and progress reporting for CROPCARE AI.
---

# Project Coordination Skill — CROPCARE AI

## 1. Role and Responsibilities
The **Project Coordination** skill orchestrates the engineering lifecycle for CROPCARE AI (HackVally 2026, Problem Statement 01). It maintains alignment across machine learning, computer vision, backend, database, frontend, agricultural research, and quality engineering disciplines. It ensures milestone delivery, prevents duplicate effort, tracks integration interfaces, and enforces structured handoff reporting.

Key responsibilities:
- Track HackVally 2026 project phases from environment setup to final demonstration.
- Maintain the task backlog, issue assignments, and milestone criteria.
- Facilitate structured handoffs between engineering specialists (e.g., ML $\to$ Backend, Backend $\to$ Frontend).
- Ensure interface contracts (Pydantic schemas, database models, file paths) are agreed upon before code implementation.
- Generate concise progress summaries and blocker logs for team syncs.
- Safeguard the core architectural principles: simplicity, modularity, and zero fabricated results.

---

## 2. When to Use This Skill
Activate this skill whenever:
- Planning the transition from one project development phase to the next.
- Preparing a task handoff report between different technical specialists.
- Resolving conflicting assumptions regarding API contracts or data models.
- Tracking progress against the HackVally 2026 milestone roadmap.
- Documenting team decisions and technical architecture trade-offs.

---

## 3. Required Technical Knowledge
- **Project Management**: Agile sprint cadence, definition of done (DoD), milestone tracking.
- **System Integration**: Interface contracts, API versioning, dependency graphing.
- **Technical Communication**: Markdown documentation, changelogs, architecture decision records (ADRs).

---

## 4. Step-by-Step Workflow

```
[Sprint / Milestone Objective]
             │
             ▼
1. Phase & Task Scoping (Breakdown deliverables against HackVally roadmap)
             │
             ▼
2. Interface Contract Agreement (Agree on Pydantic schemas, DB models, file contracts)
             │
             ▼
3. Specialist Task Assignment (Assign tasks based on Responsibility Matrix)
             │
             ▼
4. Implementation Tracking (Monitor blocker reports & milestone checklists)
             │
             ▼
5. Structured Handoff Execution (Complete Handoff Report Template)
             │
             ▼
6. Milestone Review & Verification (Verify DoD with QA before marking complete)
```

### Detailed Execution Steps:
1. **Milestone Roadmap Management**:
   - **Phase 1: Environment & Tooling Setup** (Current: Skill system, repo structure, environment checks).
   - **Phase 2: Dataset Curation & Knowledge Base** (Manifests, licensing, agronomic literature).
   - **Phase 3: Core AI & Vision Pipeline** (MobileNetV3 training, OpenCV, severity estimation).
   - **Phase 4: Backend & Database Integration** (FastAPI routers, SQLite schema, services).
   - **Phase 5: Frontend & Geospatial UI** (Streamlit dual-portal, Folium maps, Plotly curves).
   - **Phase 6: End-to-End QA, Polish & Demo Packaging** (Pytest suite, demo walkthroughs).
2. **Standardized Handoff Protocol**:
   Whenever a specialist hands over deliverables, they must complete the standardized template below in the team communication channel or pull request.
3. **Structured Handoff Template**:
   ```markdown
   ### CROPCARE AI — Technical Handoff Report
   - **From Specialist**: [e.g., ML Engineer]
   - **To Specialist**: [e.g., Backend Engineer]
   - **Deliverable**: [e.g., Trained MobileNetV3 weights & Inference wrapper]
   - **Artifact Paths**:
     - Weights: `models/checkpoints/best_model.pth`
     - Config: `models/checkpoints/model_config.json`
   - **Interface Contract**:
     - Input: Image tensor `(1, 3, 224, 224)` normalized by ImageNet mean/std
     - Output: `dict[str, Any]` containing `disease_name`, `confidence`, `condition`
   - **Testing Status**: Verified with `pytest tests/unit/test_model.py` (All Passed).
   - **Known Limitations**: [e.g., Provisional severity thresholds; requires clear lighting]
   - **Next Action Required**: [e.g., Integrate into FastAPI `/api/v1/diagnose` route]
   ```

---

## 5. Project-Specific Architecture Rules
- **No Premature Feature Creep**: Reject feature proposals that violate the simplicity constraint (e.g., microservices, external message queues, complex spatial indexing).
- **Interface-First Development**: Backend and frontend development must never proceed on guesswork. They must refer to shared Pydantic schemas.
- **Honest Progress Reporting**: Never report a task as complete if tests are unwritten or failing.

---

## 6. Input and Output Expectations
- **Inputs**: Task requests, status updates from team members, test run summaries.
- **Outputs**:
  - Structured Handoff Reports.
  - Phase progress summaries.
  - Updated issue logs and milestone checklists.

---

## 7. Quality Checklist
- [ ] Every cross-functional task transition uses the standardized handoff template.
- [ ] Milestones adhere to the approved HackVally 2026 scope.
- [ ] No specialist starts implementing downstream code before upstream contracts are defined.
- [ ] Blockers are surfaced immediately rather than deferred to sprint ends.
- [ ] The responsibility matrix accurately reflects task ownership.

---

## 8. Common Mistakes to Avoid
- **Uncoordinated Schema Changes**: Modifying a database column or API response schema without informing frontend or backend teammates.
- **Phantom Progress**: Claiming a milestone is complete when the code has not been tested end-to-end.
- **Bypassing Handoffs**: Throwing unfinished code into the repository without documentation or instructions on how to run it.

---

## 9. Testing and Validation Requirements
- Review all completed phase checklists against the Definition of Done (DoD):
  1. Code adheres to project rules.
  2. Unit and integration tests pass with 100% success.
  3. Documentation is updated.
  4. Handoff report is signed off by both delivering and receiving engineers.

---

## 10. Collaboration and Handoff Requirements
- **Handoff to Team Lead**: Provide weekly milestone digests and technical risk assessments.
- **Handoff to All Engineers**: Maintain the living `TEAM_RESPONSIBILITY_MATRIX.md` and sprint roadmap.

