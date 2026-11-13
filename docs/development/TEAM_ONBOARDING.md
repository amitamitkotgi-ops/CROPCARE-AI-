# CROPCARE AI — Team Engineering Onboarding Guide

Welcome to the **CROPCARE AI** engineering team for HackVally 2026, Problem Statement 01.

This guide provides step-by-step instructions for setting up your local development environment on **Windows 11**, accessing workspace skills and specialist agents in **Google Antigravity**, and following our team collaboration standards.

---

## 1. Prerequisites and Phase 1 Environment Checks

Before cloning or executing any project code, verify that your Windows 11 workstation has the required foundation installed.

Open **PowerShell** (Run as Administrator or standard user) and execute the following Phase 1 verification checks:

```powershell
# 1. Verify Python Version (Must be Python 3.10, 3.11, or 3.12)
python --version
# Expected: Python 3.10.x, 3.11.x, or 3.12.x

# 2. Verify pip Version
pip --version
# Expected: pip 23.x or higher

# 3. Verify Git Version
git --version
# Expected: git version 2.40.x or higher
```

> [!IMPORTANT]
> If Python is not recognized, install Python 3.11 from [python.org](https://www.python.org/) and ensure you check **"Add Python to PATH"** during installation.

---

## 2. Installing Google Antigravity

1. Download the official Google Antigravity installer for Windows from your authorized team distribution portal.
2. Run the installer and follow on-screen prompts.
3. Launch Google Antigravity from the Windows Start Menu.

---

## 3. Cloning the CROPCARE AI Repository

In PowerShell, navigate to your preferred development folder and clone the repository:

```powershell
# Navigate to your workspace directory
cd C:\Users\$env:USERNAME\OneDrive\Desktop

# Clone the repository
git clone https://github.com/YourTeamOrg/CROPCARE_AI.git

# Enter project root
cd CROPCARE_AI
```

---

## 4. Opening the Workspace in Antigravity

1. Launch Google Antigravity.
2. Select **File > Open Folder...** (or press `Ctrl + K, Ctrl + O`).
3. Select the cloned folder: `C:\Users\<YourUsername>\OneDrive\Desktop\CROPCARE_AI`.
4. Antigravity will automatically index the workspace and detect the project customization files located in `.agents/`.

---

## 5. How Antigravity Discovers Skills, Agents, and Rules

Our workspace uses Antigravity's native project discovery mechanism:

- **Workspace Skills**: Located in `.agents/skills/<skill-name>/SKILL.md`. Antigravity indexes the `name` and `description` YAML frontmatter from every skill. The full content is progressively loaded on-demand when activated by a prompt or workflow.
- **Specialist Agents**: Located in `.agents/agents/<agent-name>.md`. Defines role-specific guidelines, boundaries, and skill assignments.
- **Project Rules**: Located in `.agents/rules/*.md`. Automatically enforced by Antigravity during relevant reasoning turns.

Because these configurations live inside the repository in `.agents/`, **every team member shares identical project skills, constraints, and coding standards**.

> [!NOTE]
> Never put personal machine configurations or global settings (`~/.gemini/config/`) into the Git repository. Keep the repository clean and shareable.

---

## 6. Inspecting Active Customizations in Antigravity

To verify that Antigravity has discovered your workspace skills and rules:
1. Open a new chat session in the Antigravity assistant panel.
2. Type a query such as:
   `What project skills and specialist agents are available in this workspace?`
3. Antigravity will report the 15 project skills and 5 specialist agents configured under `.agents/`.
4. If skills do not appear immediately, trigger a workspace reload in Antigravity (`Developer: Reload Window` from the Command Palette, `Ctrl + Shift + P`).

---

## 7. Using Skills and Custom Agents

You can invoke specialized assistance by tagging or referencing the specialist agents in your instructions:
- **ML & Computer Vision**: Ask the `@ml-engineer` to review MobileNetV3 architectures or OpenCV Grad-CAM logic.
- **Backend & Database**: Ask the `@backend-engineer` to structure FastAPI routers or SQLAlchemy models.
- **Frontend & Visualizations**: Ask the `@frontend-engineer` to craft Streamlit pages or Folium maps.
- **Agricultural Grounding**: Ask the `@agricultural-researcher` to verify symptom profiles against ICAR standards.
- **Testing & Verification**: Ask the `@qa-engineer` to generate Pytest fixtures or verify API responses.

---

## 8. Git Collaboration Workflow

To prevent team merge conflicts and ensure code quality, all engineers must follow this workflow:

### A. Update Main from GitHub
```powershell
git checkout main
git pull origin main
```

### B. Create a Dedicated Feature Branch
Always create a descriptive branch for your task:
```powershell
# Format: feature/<domain>-<short-description>
git checkout -b feature/ml-mobilenet-loss-weighting
```

### C. Local Virtual Environment Setup
Create and activate an isolated Python virtual environment:
```powershell
# Create venv
python -m venv venv

# Activate venv on Windows PowerShell
.\venv\Scripts\Activate.ps1
```

*(If PowerShell blocks script execution, run `Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned` once).*

### D. Run Automated Tests Before Committing
```powershell
pytest tests/ -v
```

### E. Commit and Push
```powershell
git add <specific-files-you-changed>
git commit -m "feat(ml): implement weighted cross entropy for imbalanced classes"
git push -u origin feature/ml-mobilenet-loss-weighting
```

### F. Submit a Pull Request
1. Open GitHub and navigate to the CROPCARE AI repository.
2. Click **Compare & pull request**.
3. Fill out the PR template, including the **Technical Handoff Report**.
4. Request review from the relevant specialist and QA Engineer.

---

## 9. Conflict Avoidance and Team Hygiene

1. **Never Commit Secrets**: Check `git status` before committing. Ensure `.env`, database files (`cropcare.db`), and model weights (`*.pth`) are never staged.
2. **Interface-First Communication**: Coordinate with the Backend and Frontend specialists before altering any Pydantic schemas or database columns.
3. **Pull Frequently**: Pull changes from `origin main` into your feature branch daily (`git merge main`) to catch conflicts early.
4. **Independent Modules**: Work within your designated module boundaries as assigned in `docs/development/TEAM_RESPONSIBILITY_MATRIX.md`.

