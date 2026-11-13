---
description: "Enforces Git branching discipline, task ownership, structured handoffs, and repository hygiene for CROPCARE AI."
---

# Team Collaboration Rule — CROPCARE AI

## 1. Git Branching Discipline
- **Protected Main Branch**: Direct commits to the `main` branch are strictly prohibited. All work must be conducted on feature or bugfix branches:
  - `feature/<module-name>-<short-description>` (e.g., `feature/ml-mobilenetv3-head`)
  - `fix/<issue-name>` (e.g., `fix/cv-blur-division-by-zero`)
  - `docs/<doc-name>` (e.g., `docs/onboarding-guide-update`)
- **Pull Request Protocol**: Merging into `main` requires a Pull Request (PR) with:
  1. Clear description of deliverables.
  2. Evidence of passed Pytest automated tests.
  3. Sign-off from at least one peer or specialist reviewer.

## 2. Clear Task Ownership and Interface Contracts
- **Respect the Responsibility Matrix**: Engineers must work within their designated technical domain as specified in `docs/development/TEAM_RESPONSIBILITY_MATRIX.md`.
- **Interface-First Collaboration**: Before implementing frontend or ML integration code, the Backend Engineer, Frontend Engineer, and ML Engineer must agree on the Pydantic request/response schema. Uncoordinated unilateral changes to schemas or database models are prohibited.
- **No Unapproved Overwrites**: Never delete, refactor, or overwrite a teammate's module or database migration without prior consultation and documented approval.

## 3. Mandatory Structured Handoffs
- **Handoff Documentation**: Cross-specialist transitions (e.g., ML Engineer delivering model weights to the Backend Engineer) must include a completed **Technical Handoff Report** detailing artifact paths, input/output contracts, test commands, and known limitations.
- **Verification Gate**: The receiving engineer must run the supplied verification test command before accepting the handoff.

## 4. Strict Repository Hygiene
- **Never Commit Secrets**: Never commit `.env` files, API keys, database passwords, or personal credentials. Always use `.env.example` with placeholder strings.
- **Never Commit Raw Datasets**: Image archives and raw dataset folders (`data/raw/`, `data/processed/`) must remain on local disks and be ignored via `.gitignore`. Share datasets via external shared team storage and version-controlled JSON manifests.
- **Never Commit Large Model Weights**: Large `.pth` binary checkpoints ($>50\text{ MB}$) must not be committed to Git. Store checkpoints locally in `models/checkpoints/` or use designated artifact storage.
- **Never Commit Local Databases**: SQLite database files (`*.db`, `*.sqlite`) are local runtime artifacts and must be excluded from Git commits.

