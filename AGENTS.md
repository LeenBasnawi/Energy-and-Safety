# AGENTS.md

This file provides guidance to agents when working with code in this repository.

## Project Overview

Energy & Safety is a hackathon MVP for predictive maintenance and OT incident analysis.

The implemented MVP includes:

- V6 Compact inference model (`src/inference/v6_inference.py`)
- Incident-analysis agent (`src/agent/incident_agent.py`)
- Pytest test suite (`tests/`)
- FastAPI backend (`api/`)
- React / TypeScript frontend (`frontend/`)
- IBM watsonx Orchestrate tools and native agent definition
  (`orchestrate_tool/`, `orchestrate_agent.yaml`)
- Project-grounded RAG knowledge layer (`knowledge/`)
- Trained model artefact (`models/3w_v6_compact_final.joblib`)
- Project documentation (`docs/`)

Model 2 provides optional, non-predictive Sensor Diagnostic Evidence through the same agent. Verified dashboard demos show this section separately. It cannot alter risk, prediction or human review. The diagnostic rules are in `src/model2_diagnostics.py`.

The Model 1 predictive scope is binary:

- `NORMAL`
- `FLOW_INSTABILITY`

The system is a single-agent, human-in-the-loop decision-support prototype.

## Dataset Notes

The MVP was developed using the Petrobras open 3W dataset.

Raw source datasets are intentionally excluded from this submission repository because of their size.

The repository includes:

- Processed development outputs under `data/processed/`
- Trained model artefacts under `models/`
- Model and system documentation under `docs/`
- Reproducible inference, agent, API, frontend, and test code

Raw source data must remain read-only if reintroduced locally for development or reproduction.

## Directory Layout

```text
api/                 # FastAPI backend
data/processed/      # Model-development outputs and audit artefacts
data/incidents/      # Runtime incident persistence location
docs/                # Project documentation
frontend/            # React / TypeScript frontend
knowledge/           # RAG corpus
models/              # Trained model artefacts
orchestrate_tool/    # watsonx Orchestrate tool package
src/                 # Core Python source modules
tests/               # Pytest test files
tools/               # Local tool entry points
```

## Code Style Conventions

- Primary language: **Python**
- Use clear, modular, testable code
- Keep inference logic separated from API and UI layers
- Keep safety constraints explicit and testable
- Do not introduce autonomous OT control actions
- Preserve the human-in-the-loop safety contract
- Place reusable Python logic in `src/`
- Keep deployment-specific copies under `orchestrate_tool/` synchronized with the corresponding core modules when intentionally updated

## Safety Contract

The following safety rules are fundamental to the project:

- `autonomous_action_allowed = False`
- No autonomous shutdown
- No equipment or pipeline isolation
- No personnel evacuation
- No setpoint or parameter changes
- No commands to DCS, SCADA, PLC, or SIS
- Consequential actions require authorised human approval
- Project guidance must not be presented as an approved site SOP

## Testing

- **pytest** is used for automated testing
- Current validated status: **166 tests passed, 0 failures**

Run all tests:

```bash
venv/Scripts/python.exe -m pytest tests/
```

Run a single test:

```bash
venv/Scripts/python.exe -m pytest tests/test_<module>.py::test_<function>
```

## Build / Environment

- Python 3.12
- scikit-learn `1.7.2` is required to match the saved model artefact
- Backend dependencies are listed in:
  - `requirements.txt`
  - `api-requirements.txt`
- Frontend dependencies are managed through `frontend/package.json`
- Recommended Python environment: `venv`
- Secrets must be stored in a local `.env` file and must never be committed

## Submission Scope

This repository represents the validated hackathon MVP only.

Model 2 research scripts and processed results are retained as scientific provenance. Predictive Model 2 work is suspended. See docs/model2_target_strategy.md and data/processed/model2/.

Any future model expansion, additional event classes, live OT integration, or production deployment requires separate validation and must preserve the current human-in-the-loop safety constraints.