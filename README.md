# AI-Powered Predictive Maintenance & OT Incident Analyst Agent

**Energy & Safety — IBM SkillsBuild AI Experiential Learning Lab — Hackathon MVP**

---

## Live Demo

[Open the Energy & Safety Dashboard](https://energy-safety-leen.onrender.com)

The free Render backend may take a minute to wake up after inactivity. Use demo data only. Incident history is shared and may reset.

## Problem

Well operators interpret pressure readings alongside alarms, maintenance records
and shift notes. A classification alone leaves a practical question unanswered.
How much usable sensor evidence supports a review of this window?

## Current MVP

One **Incident Analyst Agent** returns two distinct kinds of evidence through
`POST /api/analyse`. React displays the result from FastAPI in one panel.

| Responsibility | What the operator sees |
|---|---|
| Model 1 / V6 Compact | **Predictive Assessment** for a completed P-TPT window. The classifier returns `NORMAL` or `FLOW_INSTABILITY` and a probability. |
| Agent context | The prediction, probability and relevant alarms determine LOW, MEDIUM or HIGH risk. Maintenance and operator notes provide context. MEDIUM and HIGH require human review. |
| Model 2 / optional | **Sensor Diagnostic Evidence** describes availability, constant readings, historical deviation, cross-sensor direction, evidence level, limitations and provenance. |

The agent finishes its assessment before attaching diagnostics. Evidence level
describes measurement support only. It cannot alter a prediction, recommendation,
risk level or review requirement. See the [architecture diagram](docs/system_architecture.md#architecture-diagram).

**Decision support only.** `autonomous_action_allowed = False`. Consequential
actions always require authorized human review, including when the review flag
is false. This prototype has no live OT connection, control interface or safety
certification. A NORMAL result does not establish safe conditions.

## Run locally

The working project uses Windows PowerShell, Python 3.12 in `venv`, scikit-learn
1.7.2 and Node.js 20.20 with npm. Keep the supplied
`models/3w_v6_compact_final.joblib` in place. No training or raw data download
is needed for the dashboard.

For a fresh environment only, run from the project root.

```powershell
py -3.12 -m venv venv
.\venv\Scripts\python.exe -m pip install -r requirements.txt -r api-requirements.txt
cd frontend
npm install
cd ..
```

Start FastAPI from the project root in one terminal.

```powershell
.\venv\Scripts\uvicorn.exe api.main:app --host 127.0.0.1 --port 8001
```

Start Vite from a second terminal at the project root.

```powershell
cd frontend
npm run dev
```

Open [the dashboard](http://localhost:5173) or [FastAPI docs](http://127.0.0.1:8001/docs).
Vite proxies `/api` requests to port 8001. Local analysis works without chat credentials.

## Demo walkthrough

Select a scenario, then click **Analyse**. The scenario buttons populate the form
without submitting it. Compare the assessment and the sensor table.

| Scenario | Model 1 | Risk | Human review | Model 2 evidence | P-TPT |
|---|---|---|---|---|---|
| Normal | NORMAL, 9.1% | LOW | No | Insufficient | Constant |
| Review Required | NORMAL, 46.2% | MEDIUM | Yes | Limited | Varying |
| Synthetic High-Risk Stress Test | FLOW_INSTABILITY, 100.0% | HIGH | Yes | Limited | Varying |

The review scenario includes a relevant pressure alarm. The high-risk fixture
is synthetic and does not represent a field incident. The constant Normal
fixture illustrates why a low predicted risk can coexist with little sensor evidence.

- Each demo supplies only 600 P-TPT readings. Timing is illustrative. The other
  four channels, history and cross-sensor comparison are unavailable.
- For manual analysis paste finite pressure samples separated by commas or
  whitespace. The minimum is 60. Prefer 600 samples at 1 Hz to match evaluation.
  Editing the samples or well ID clears the demo association. Manual submissions
  keep the original assessment without a diagnostic panel.
- Analyses create local SQLite records. Refresh Incident History to acknowledge
  a required review or export JSON or Markdown. Acknowledgement records who
  reviewed the result. It grants no operational authorization. The optional
  diagnostics appear only in the live result.

## watsonx Orchestrate and project guidance

The dashboard chat uses `POST /api/chat` and a conversation thread. It requires
the configured `energy_safety_incident_agent` in watsonx Orchestrate. Supply
`WXO_URL` and `WATSONX_ORCHESTRATE_API_KEY` only in the backend environment or
ignored root `.env`. Keep credentials out of browser code and shared materials.

Example placeholders for local chat configuration only.

```dotenv
WATSONX_ORCHESTRATE_API_KEY=<your-api-key>
WXO_URL=<your-instance-url>
```

The native agent can call the packaged `analyse_incident` tool or
`retrieve_project_guidance`. The latter uses TF-IDF retrieval over three project
documents for source-attributed answers (RAG). Try asking what MEDIUM risk means
and then ask for the source. The corpus contains prototype guidance only.
Approved site procedures are outside its scope. Dashboard analysis does not
depend on chat, and the packaged tool does not receive the live Model 2 section.

## Validation

From the project root, run the complete Python suite and the frontend build.
The build runs TypeScript followed by Vite.

```powershell
.\venv\Scripts\python.exe -m pytest tests/ --rootdir=. -q
npm --prefix frontend run build
```

Final local verification passed **166 Python tests** with zero failures.
TypeScript and the Vite production build passed. The suite reported a
Starlette TestClient deprecation warning and Vite flagged a large bundle.
There is no separate frontend test script.

The live smoke check covered all three scenarios and manual submission in
Chrome through the Vite proxy. It checked the rendered output against the API
and used an isolated incident database. Earlier chat checks are recorded in the
[Orchestrate integration notes](docs/watsonx_orchestrate_integration.md).

## Limitations and research history

- V6 was developed on four Petrobras 3W wells and tested on four other wells.
  Performance on new operating conditions is uncertain. Window classification
  does not establish advance warning or identify other event types.
- The standalone diagnostic module accepts five channels and optional strictly
  preceding history. The current demo cannot show historical deviation or
  agreement across channels. Diagnostic evidence does not establish a cause.
- Cross-well research did not support deploying a second classifier. Predictive
  Model 2 research remains suspended. The [scope decision](docs/model2_target_strategy.md)
  and [pairwise audit](data/processed/model2/pairwise_scope_audit/summary.txt)
  explain why. Experimental scripts and `data/processed/model2/` are retained
  for reproducibility and do not train models during dashboard use.

Raw datasets are excluded from this submission. To reproduce offline audits,
obtain the Petrobras 3W data separately and keep it read-only under `data/raw/3W/`.

## IBM Bob Evidence

IBM Bob (IBM's AI coding assistant) was used throughout the development lifecycle:

- Dataset exploration and raw-data validation
- Preprocessing pipeline and feature engineering
- Model training, LOWO cross-validation, and threshold selection
- Inference module design and test-suite construction
- Incident-agent workflow implementation
- FastAPI backend and SQLite persistence layer
- React / TypeScript frontend
- watsonx Orchestrate tool and agent integration
- RAG knowledge base and TF-IDF retrieval engine
- Documentation writing, review, and submission preparation

The original IBM Bob task export remains local because it contains machine-specific paths.

---

## Documentation

| Document | Description |
|---|---|
| [`docs/v6_model_card.md`](docs/v6_model_card.md) | Model specification, feature set, training data, LOWO metrics, final test metrics, limitations |
| [`docs/incident_agent_workflow.md`](docs/incident_agent_workflow.md) | Agent I/O contract, risk classification logic, evidence structure, recommended actions |
| [`docs/watsonx_orchestrate_integration.md`](docs/watsonx_orchestrate_integration.md) | Single-agent architecture, tool descriptions, chat path, authentication, safety |
| [`docs/system_architecture.md`](docs/system_architecture.md) | Full system architecture diagram (Mermaid), IBM design dimension mapping |
| [Model 2 diagnostics](docs/model2_diagnostics.md) | Sensor quality, historical comparison and evidence rules |
| [Model 2 scope decision](docs/model2_target_strategy.md) | Current scope and historical label research |
