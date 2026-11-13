---
description: "Enforces Python coding standards, strict type hinting, modular design, error handling, and Windows 11 path safety for CROPCARE AI."
---

# Coding Standards Rule — CROPCARE AI

## 1. Code Style and Formatting
- **PEP 8 Compliance**: All Python code must strictly follow PEP 8 style conventions (4-space indentation, 100-character line length limit, snake_case for functions and variables, PascalCase for classes, UPPER_CASE for constants).
- **Explicit Imports**: Group imports in standard order: (1) Standard library, (2) Third-party packages, (3) Local application modules. Never use wildcard imports (`from module import *`).
- **Docstrings & Comments**: Every public function, class, and API endpoint must include a descriptive docstring documenting purpose, parameters (`Args:`), return values (`Returns:`), and potential exceptions (`Raises:`).

## 2. Strong Typing and Validation
- **Type Annotations**: Mandatory type hints on all function signatures and class attributes using Python's `typing` module or native 3.10+ types (`int | None`, `list[str]`, `dict[str, Any]`).
- **Pydantic Validation**: All external boundaries (FastAPI requests, responses, environment variables, JSON configs) must be validated using Pydantic v2 schemas (`BaseModel`).
- **No Untyped Dictionaries**: Avoid passing untyped, unstructured nested dictionaries between service layers. Use typed dataclasses or Pydantic models.

## 3. Modular Single-Responsibility Design
- **Single Responsibility Principle (SRP)**: Each function and class must perform one well-defined task. Route handlers must only parse inputs, call services, and return responses. Business logic belongs in services; query logic belongs in repositories.
- **Pure Functions**: Image processing and mathematical algorithms (blur detection, risk scoring, lesion percentage calculation) must be written as pure, deterministic functions where possible.

## 4. Robust Error Handling
- **Specific Exceptions**: Never use bare `except:` blocks or catch generic `Exception` without re-raising or logging the specific cause. Catch targeted exceptions (`FileNotFoundError`, `ValueError`, `cv2.error`).
- **Graceful Failure**: Never allow an unhandled exception to crash the server or frontend. Return clean, user-friendly error messages with appropriate HTTP status codes (400, 404, 422, 500).
- **No Leaking Tracebacks**: Never expose internal tracebacks, server paths, or raw database errors to client end-users.

## 5. Cross-Platform Windows 11 Safety
- **Path Handling**: ALWAYS use `pathlib.Path` for path manipulations. Never use string concatenation (`"path/" + filename` or `"path\\" + filename`).
- **Encoding**: Explicitly specify `encoding="utf-8"` on all file read and write operations.
- **Resource Management**: Always use context managers (`with open(...)`, `with engine.connect()`) to ensure file descriptors and database connections are closed immediately, preventing file-lock collisions on Windows.

