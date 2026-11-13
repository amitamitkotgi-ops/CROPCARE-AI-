---
name: qa-testing
description: Responsible for test strategy, Pytest test suite architecture, unit testing, FastAPI endpoint testing, AI model verification, synthetic fixtures, and regression testing for CROPCARE AI.
---

# QA Testing Skill — CROPCARE AI

## 1. Role and Responsibilities
The **QA Testing** skill guarantees the stability, accuracy, and reliability of all CROPCARE AI subsystems using **Pytest**. It defines automated test strategies across unit, integration, API, and computer vision layers, preventing regressions, catching edge cases, and verifying that all reported metrics and model predictions reflect genuine, reproducible test executions.

Key responsibilities:
- Architect and maintain the `tests/` directory with clear isolation between unit, integration, and end-to-end tests.
- Create reusable synthetic test fixtures (synthetic images with known shapes/colors, in-memory SQLite databases, mock weather payloads).
- Test FastAPI endpoints using `starlette.testclient.TestClient` or `httpx.AsyncClient` without requiring a live server process.
- Implement model evaluation tests: assert output tensor dimensions, probability normalization ($\sum p_i \approx 1.0$), and deterministic inference behavior.
- Validate error handling and boundary conditions (corrupt images, zero-byte uploads, extreme weather inputs, divide-by-zero leaf masks).
- Enforce the non-negotiable rule: **Never fabricate test results, benchmark metrics, or code coverage percentages**.

---

## 2. When to Use This Skill
Activate this skill whenever:
- Adding or modifying backend endpoints, service functions, or database repositories.
- Upgrading or evaluating new PyTorch model checkpoints.
- Creating test fixtures and mock datasets for offline development.
- Running regression test suites before git commits or pull requests.
- Investigating uncaught exceptions or unexpected edge-case behaviors reported by users.

---

## 3. Required Technical Knowledge
- **Test Framework**: `pytest`, `pytest-cov`, `pytest-asyncio`.
- **API Testing**: FastAPI `TestClient`, HTTP status codes, headers, multipart form simulation.
- **Fixture Design**: Synthetic image generation with NumPy/OpenCV (`np.zeros`, `cv2.circle`), parameterized testing (`@pytest.mark.parametrize`).
- **Mocking**: `unittest.mock` (`patch`, `MagicMock`) for decoupling external network or filesystem calls during fast unit runs.

---

## 4. Step-by-Step Workflow

```
[Code / Model Modification]
             │
             ▼
1. Test Target & Scope Identification (Unit, API, Vision, or DB layer)
             │
             ▼
2. Fixture Preparation (conftest.py: in-memory DB, dummy image, mock model)
             │
             ▼
3. Test Case Authoring (Normal paths, boundary conditions, invalid inputs)
             │
             ▼
4. Test Execution (pytest -v --disable-warnings)
             │
             ▼
5. Assertion & Invariant Verification (Status codes, shapes, math invariants)
             │
             ▼
6. Coverage & Regression Logging (Record genuine outputs; report failures)
```

### Detailed Execution Steps:
1. **Directory Structure**:
   ```
   tests/
   ├── conftest.py               # Shared fixtures (in-memory DB, test images)
   ├── unit/
   │   ├── test_computer_vision.py
   │   ├── test_segmentation.py
   │   ├── test_progression.py
   │   └── test_environmental_risk.py
   ├── integration/
   │   ├── test_database.py
   │   └── test_rag_pipeline.py
   └── api/
       ├── test_diagnosis_endpoints.py
       └── test_reports_endpoints.py
   ```
2. **Synthetic Image Fixtures**:
   Generate synthetic test images programmatically in `conftest.py` rather than committing bulky binary test images to Git:
   ```python
   @pytest.fixture
   def synthetic_leaf_image(tmp_path):
       # Create 224x224 green image with a brown lesion square in center
       img = np.zeros((224, 224, 3), dtype=np.uint8)
       img[:] = (34, 139, 34)  # Green background
       img[90:130, 90:130] = (19, 69, 139)  # Brown lesion
       path = tmp_path / "test_leaf.jpg"
       cv2.imwrite(str(path), img)
       return str(path)
   ```
3. **Parametric API Testing**:
   Use `@pytest.mark.parametrize` to systematically test validation boundaries on weather inputs, image headers, and severity categories.
4. **Execution Command**:
   Execute standard tests with:
   `pytest tests/ -v`

---

## 5. Project-Specific Architecture Rules
- **Approved Tools**: Pytest and standard Python testing libraries. No complex commercial test harnesses.
- **Deterministic & Fast**: Unit tests must run in seconds without requiring GPU hardware or live internet connectivity.
- **Honest Test Execution**: Never mock away the actual logic being tested to artificially pass a test. Never hardcode return values to simulate a passing model.
- **Windows 11 Compatibility**: All file paths in tests must use `pathlib.Path` or `tmp_path` fixtures to ensure safe file creation and cleanup on Windows.

---

## 6. Input and Output Expectations
- **Inputs**: Application source modules, test fixtures, synthetic input files.
- **Outputs**:
  - Console test summary (PASSED / FAILED counts, execution duration).
  - Test failure logs with detailed traceback diagnostics.
  - Coverage report (when requested via `pytest --cov=app`).

---

## 7. Quality Checklist
- [ ] Tests execute cleanly from project root via `pytest`.
- [ ] In-memory SQLite database is used for database tests to prevent modifying `data/cropcare.db`.
- [ ] Edge cases tested: empty files, huge files, corrupted images, extreme weather numbers.
- [ ] Temporary files created during test runs are automatically cleaned up via `tmp_path`.
- [ ] Zero unhandled warnings or resource leaks (e.g., unclosed file descriptors).

---

## 8. Common Mistakes to Avoid
- **Testing with Production Database**: Pointing tests at `data/cropcare.db` and polluting or wiping real inspection data.
- **Flaky Image Tests**: Relying on strict float equality (`assert score == 0.14562`) instead of `pytest.approx(0.145, abs=1e-2)` for floating-point computer vision math.
- **Committing 100 MB of Test JPEGs**: Bloating the Git repository with dozens of high-res test images instead of using programmatic synthetic fixtures.

---

## 9. Testing and Validation Requirements
- All tests must pass before code is merged into `main`.
- Self-test the test runner: intentionally break an assertion and confirm the test suite fails properly.

---

## 10. Collaboration and Handoff Requirements
- **Handoff to All Engineers**: Provide standardized test fixtures in `conftest.py` so every specialist can write unit tests for their specific modules effortlessly.
- **Handoff to Security & Deployment**: Provide the clean `pytest tests/` command line invocation for CI pipeline integration.

