---
name: security-deployment
description: Responsible for application security, secret management, role-based access, input sanitization, Windows 11 local runtime execution, and clean GitHub repository hygiene for CROPCARE AI.
---

# Security & Deployment Skill — CROPCARE AI

## 1. Role and Responsibilities
The **Security & Deployment** skill safeguards the CROPCARE AI application against common security vulnerabilities, establishes reproducible Windows 11 execution environments, manages credentials and secrets responsibly, and enforces strict Git hygiene to protect repository health.

Key responsibilities:
- Manage environment variables and secrets via `.env.example` templates and `.env` local files, strictly preventing secret leaks.
- Implement input validation and sanitization on uploaded files: protect against decompression bombs, image file header spoofing, path traversal, and buffer overruns.
- Configure role-based permissions separating unauthenticated Farmer diagnostic routes from authenticated Expert/Agronomist verification endpoints.
- Establish clean, reproducible local Windows 11 deployment runbooks (virtual environment setup, service launch sequences).
- Enforce repository hygiene: prevent committing large datasets, raw video/image dumps, binary `.pth` model checkpoints ($>50\text{ MB}$), SQLite databases, or private credentials into Git.

---

## 2. When to Use This Skill
Activate this skill whenever:
- Adding or modifying environment configuration variables (e.g., API keys, log levels, file paths).
- Implementing authentication or role-based access control for the Expert Dashboard.
- Setting up or troubleshooting the local Windows 11 runtime environment.
- Reviewing Git staging diffs for accidental commits of credentials, large models, or datasets.
- Hardening file upload endpoints against security exploits.

---

## 3. Required Technical Knowledge
- **Security Principles**: Principle of least privilege, input sanitization, OWASP Top 10 for API security.
- **Python Security**: Safe image opening with Pillow/OpenCV (setting `Image.MAX_IMAGE_PIXELS` to prevent decompression bombs), secure temporary file creation with `tempfile`.
- **Environment & Secrets**: `python-dotenv`, Pydantic `BaseSettings` for strongly-typed environment parsing.
- **Windows 11 Runtime**: PowerShell execution policies, virtual environment activation (`venv\Scripts\Activate.ps1`), path handling with spaces.
- **Git Hygiene**: `.gitignore` configuration, Git LFS (if explicitly approved, else local checkpoint storage), pre-commit hooks.

---

## 4. Step-by-Step Workflow

```
[Configuration / Deployment Task]
               │
               ▼
1. Secret & Environment Auditing (Check .env.example contains no real API keys)
               │
               ▼
2. Input Sanitization Configuration (MIME type check, max upload limit, magic bytes)
               │
               ▼
3. Access Control Enforcement (Guard /expert endpoints with API key / auth check)
               │
               ▼
4. Local Windows 11 Launch Orchestration (Uvicorn backend + Streamlit frontend)
               │
               ▼
5. Git Staging Pre-Commit Audit (Verify no .pth, .db, or .env files staged)
```

### Detailed Execution Steps:
1. **Secret Management Pattern**:
   Create a comprehensive `.env.example`:
   ```bash
   # CROPCARE AI Environment Configuration
   APP_ENV=development
   DEBUG=True
   HOST=127.0.0.1
   PORT=8000
   DATABASE_URL=sqlite:///./data/cropcare.db
   EXPERT_API_KEY=change_me_in_local_env
   LLM_API_KEY=your_optional_llm_key_here
   MAX_UPLOAD_SIZE_MB=10
   ```
2. **File Upload Security Protocol**:
   In FastAPI upload handlers:
   - Check file size: reject payloads exceeding `MAX_UPLOAD_SIZE_MB` ($10\text{ MB}$).
   - Inspect magic bytes: verify file starts with valid JPEG/PNG magic bytes, regardless of file extension.
   - Guard decompression bombs: set `PIL.Image.MAX_IMAGE_PIXELS = 10_000_000`.
   - Prevent path traversal: save uploaded files using UUID-generated filenames, never trusting user-supplied filenames.
3. **Windows 11 Execution Runbook**:
   - Terminal 1 (Backend):
     `python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload`
   - Terminal 2 (Frontend):
     `streamlit run frontend/app.py --server.port 8501`
4. **Git Pre-Commit Hygiene**:
   Ensure `.gitignore` contains:
   ```
   .env
   data/raw/
   data/processed/
   *.db
   *.sqlite
   *.pth
   *.pt
   __pycache__/
   .pytest_cache/
   ```

---

## 5. Project-Specific Architecture Rules
- **No Hardcoded Secrets**: Under no circumstances may API keys, passwords, or tokens be hardcoded into Python files.
- **Local Isolation**: Default configurations must bind to `127.0.0.1` (localhost), not `0.0.0.0`, to prevent accidental public network exposure during local testing.
- **Lightweight Deployment**: Rely on Python standard virtual environments (`venv`) and local process execution. Do not require Docker, Kubernetes, or container daemons for the core workflow.

---

## 6. Input and Output Expectations
- **Inputs**: Environment variable configurations, uploaded file streams, deployment scripts.
- **Outputs**:
  - Sanitized file buffers.
  - Safe runtime settings parsed via Pydantic `Settings`.
  - Clean Git commit diffs verified against accidental leakage.

---

## 7. Quality Checklist
- [ ] `.env` is listed in `.gitignore` and has never been committed.
- [ ] `.env.example` exists with placeholder values only.
- [ ] Image uploads are bounded by file size and magic byte verification.
- [ ] Temporary files are purged after processing.
- [ ] Services run cleanly on Windows 11 PowerShell.

---

## 8. Common Mistakes to Avoid
- **Committing Private API Keys**: Pushing personal API keys or cloud tokens to public GitHub repositories.
- **Trusting File Extensions**: Relying solely on `.jpg` extension without checking binary file headers, allowing arbitrary file uploads.
- **Hardcoding Absolute Windows Paths**: Writing `C:\Users\Amit\...` into scripts, breaking the repository for team members.
- **Unbounded Memory Allocation**: Ingesting massive image files directly into RAM without size thresholds, crashing the process.

---

## 9. Testing and Validation Requirements
- Test upload security: attempt to upload a text file renamed to `malicious.jpg` $\implies$ assert backend returns HTTP 400 Bad Request.
- Test oversized upload: attempt to send an 11 MB payload $\implies$ assert backend returns HTTP 413 Payload Too Large.
- Verify Git status: run `git status` and verify that `data/*.db` or `models/*.pth` are ignored.

---

## 10. Collaboration and Handoff Requirements
- **Handoff to Team Onboarding**: Supply `.env.example` and Windows 11 local execution instructions for `TEAM_ONBOARDING.md`.
- **Handoff to Backend Engineer**: Provide the authentication dependency (`verify_expert_key`) for securing administrative endpoints.

