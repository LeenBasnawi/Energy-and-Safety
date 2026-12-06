# AI-Powered Predictive Maintenance & OT Incident Analyst Agent

**Energy & Safety — IBM SkillsBuild AI Experiential Learning Lab — Hackathon Project**

---

## Overview

An AI-powered, human-in-the-loop decision-support system designed to support predictive maintenance and OT incident analysis in industrial environments.

The solution combines:

- Machine-learning-based sensor analysis
- Operational context
- Agentic AI reasoning
- Project-grounded knowledge retrieval
- Human review and auditability

The current validated MVP uses a **V6 Compact binary model** for `NORMAL` vs `FLOW_INSTABILITY` detection and integrates it with a single IBM watsonx Orchestrate Incident Analyst Agent.

The repository also includes ongoing **Model 2 experimental work** exploring a future multiclass industrial-event classification capability. Model 2 is explicitly **work in progress** and is not part of the deployed MVP.

> This is a hackathon proof-of-concept and decision-support demonstration. It is not a production safety system or autonomous industrial-control solution.

---

## Problem

Operators monitoring oil-and-gas wells must simultaneously interpret sensor anomalies, active alarms, maintenance history, and shift observations to determine whether conditions are deteriorating and whether escalation is required.

This information is often fragmented across multiple sources, increasing cognitive load and potentially delaying timely intervention.

Industrial environments also require strict human oversight. Consequential actions such as:

- Equipment shutdown
- Isolation
- Evacuation
- Setpoint changes
- Industrial-control commands

must remain under the authority of qualified personnel.

The challenge is therefore to provide a timely and explainable AI risk signal while preserving human authority over every safety-critical decision.

---

## Solution

The project implements a **single-agent, tool-using, human-in-the-loop architecture**.

### Validated MVP — Model 1

The deployed MVP uses **V6 Compact**, a machine-learning pipeline based on:

- `StandardScaler`
- `LogisticRegression`
- 8 P-TPT temporal-fluctuation features
- 10-minute sensor windows

It classifies each window as:

```text
NORMAL
FLOW_INSTABILITY
```

The ML output is combined with optional operational context such as:

- Recent alarms
- Maintenance information
- Operator observations

to produce a structured incident assessment with:

- Model prediction
- Risk probability
- `LOW / MEDIUM / HIGH` risk classification
- Supporting evidence
- Recommended human-review actions
- Explicit safety constraints

### Agentic AI Layer

The same Incident Analyst Agent can:

- Analyse sensor incidents
- Retrieve project guidance
- Explain risk classifications
- Maintain conversational context
- Provide evidence and source attribution
- Refuse unsupported site-procedure requests safely

### Human-in-the-Loop

The system never executes industrial actions autonomously.

```text
autonomous_action_allowed = False
```

This constraint is preserved throughout the application.

---

## Key Capabilities

| Capability | Description |
|---|---|
| ML incident analysis | V6 Compact `NORMAL / FLOW_INSTABILITY` classification |
| Three-tier risk | `LOW / MEDIUM / HIGH` contextual risk assessment |
| Evidence traceability | Tagged `[ML]` and `[CONTEXT]` evidence |
| Human review | MEDIUM and HIGH findings require review |
| Agentic AI | Single IBM watsonx Orchestrate Incident Analyst Agent |
| Tool use | `analyse_incident` and `retrieve_project_guidance` |
| RAG | Project-grounded TF-IDF retrieval |
| Source attribution | Source ID, title, section, excerpt, and score |
| Conversational analysis | Multi-turn Incident Analyst chat |
| Thread continuity | Conversation state maintained using `thread_id` |
| Incident history | SQLite-backed analysis history |
| Acknowledgement audit | Reviewer name and timestamp |
| Incident export | JSON and Markdown |
| Demo scenarios | Reproducible LOW / MEDIUM / HIGH demonstrations |
| Safe SOP refusal | Refuses to invent approved operating procedures |
| OT safety boundary | No autonomous shutdown, isolation, evacuation, or control commands |

---

## Architecture

```text
                         Operator
                            │
                            ▼
                  ┌───────────────────┐
                  │  React Dashboard  │
                  │  localhost:5173   │
                  └─────────┬─────────┘
                            │
             ┌──────────────┴──────────────┐
             │                             │
     POST /api/analyse              POST /api/chat
             │                             │
             ▼                             ▼
      ┌──────────────┐             ┌──────────────┐
      │   FastAPI    │             │   FastAPI    │
      │   Backend    │             │   Backend    │
      └──────┬───────┘             └──────┬───────┘
             │                             │
             │ Direct analysis             │ Orchestrate SDK
             ▼                             ▼
 ┌──────────────────────┐       ┌──────────────────────────┐
 │ Incident Analysis    │       │ IBM watsonx Orchestrate │
 │ incident_agent.py    │       │ Incident Analyst Agent  │
 └──────────┬───────────┘       └────────────┬─────────────┘
            │                                │
            ▼                   ┌────────────┴────────────┐
 ┌──────────────────────┐       │                         │
 │ V6 Compact Model     │       ▼                         ▼
 │ StandardScaler       │  analyse_incident    retrieve_project_guidance
 │ LogisticRegression   │       │                         │
 │                      │       │                         ▼
 │ NORMAL               │       │               TF-IDF Knowledge Base
 │ FLOW_INSTABILITY     │       │
 └──────────────────────┘       │
                                ▼
                       ┌──────────────────┐
                       │   Human Review   │
                       │                  │
                       │ Consequential    │
                       │ decisions remain │
                       │ human-authorised │
                       └──────────────────┘
```

Persistence:

```text
SQLite
data/incidents/incidents.db
```

Used for:

- Incident history
- Review acknowledgement
- Audit timestamps
- Exportable records

---

## Agentic AI Behaviour

The agent is:

```text
energy_safety_incident_agent
```

and follows a single-agent tool-using workflow.

| Phase | Implementation |
|---|---|
| **Know** | Retrieve relevant project guidance using TF-IDF RAG |
| **Decide** | Interpret ML signal, contextual evidence, and user request |
| **Do** | Call the appropriate analysis or retrieval tool |
| **Explain** | Present evidence, sources, risk, and limitations |
| **Human Review** | Preserve human authority over consequential decisions |

Available tools:

```text
analyse_incident
retrieve_project_guidance
```

The project intentionally uses **one Incident Analyst Agent**, rather than separate agents for each capability.

---

## RAG / Knowledge Layer

The project includes a deterministic project-grounded retrieval layer.

### Retrieval Method

```text
TF-IDF cosine similarity
```

No external embedding service is required.

### Knowledge Corpus

```text
knowledge/model_limitations.md
knowledge/risk_classification_guidance.md
knowledge/sensor_data_requirements.md
```

Retrieved results include:

- `source_id`
- Title
- Section
- Excerpt
- Similarity score

Possible retrieval states include:

```text
FOUND
NO_RELEVANT_GUIDANCE
RETRIEVAL_ERROR
```

### Safety Boundary

The knowledge base contains **prototype project guidance only**.

It does not contain approved site operating procedures.

If the user asks for an approved shutdown or site procedure that is not available in the corpus, the agent does not invent one.

---

## Human Oversight & Governance

| Property | Implementation |
|---|---|
| `autonomous_action_allowed` | Always `False` |
| Autonomous shutdown | Not implemented |
| Equipment / pipeline isolation | Not implemented |
| Personnel evacuation | Not implemented |
| Setpoint changes | Not implemented |
| DCS commands | Not implemented |
| SCADA commands | Not implemented |
| PLC commands | Not implemented |
| SIS commands | Not implemented |
| Consequential decisions | Require authorised human review |
| Evidence traceability | ML and contextual evidence are surfaced explicitly |
| RAG traceability | Retrieved guidance identifies its source |
| Review acknowledgement | Reviewer name and timestamp recorded |
| Credential handling | IBM credentials remain server-side |

The system supports decision-making.

It does **not** replace the responsible operator, engineer, or safety authority.

---

# Model Development

## Model 1 — V6 Compact

**Status: Validated MVP / Integrated**

Model 1 is the machine-learning model currently used by the application.

### Input

P-TPT sensor windows.

### Window

Approximately:

```text
10 minutes at 1 Hz
```

### Features

8 temporal-fluctuation features derived from P-TPT.

### Pipeline

```text
StandardScaler
      ↓
LogisticRegression
      ↓
NORMAL / FLOW_INSTABILITY
```

### Output

The inference layer returns structured information including:

- Model prediction
- Risk probability
- Classification threshold
- Model version

### Final Artifact

```text
models/3w_v6_compact_final.joblib
```

### Runtime Inference

```text
src/inference/v6_inference.py
```

Model 1 is the only trained model currently integrated into the production path of this hackathon MVP.

---

# Model 2 — Experimental Multiclass Extension

**Status: Experimental / Work in Progress**

Model 2 is an ongoing research and development extension included in this repository to document the next modelling direction explored during the hackathon.

It is **not** a second agent.

The intended architecture remains:

```text
One Incident Analyst Agent
        +
Multiple analytical tools / ML capabilities
```

Model 2 is intended to investigate whether the system can eventually distinguish between multiple industrial operating or event conditions rather than only the current binary V6 scope.

### Provisional Model 2 Scope

The currently investigated class scope includes:

```text
NORMAL
FLOW_INSTABILITY
SEVERE_SLUGGING
HYDRATE_IN_SERVICE_LINE
```

These classes remain subject to data-quality, sensor-coverage, separability, and validation results.

### Candidate Sensors Under Investigation

Model 2 development has investigated availability and usefulness of sensors including:

```text
P-TPT
P-PDG
T-TPT
P-MON-CKP
T-JUS-CKP
```

The final feature set has **not** been fixed.

Sensor inclusion must be supported by measured coverage across classes and wells and must avoid leakage or dataset-specific shortcuts.

### Work Completed So Far

The repository includes Model 2 exploratory work covering areas such as:

- Label auditing
- Sensor coverage analysis
- Class separability analysis
- Transient behaviour investigation
- Transition-window analysis
- Transition-feature investigation
- Dataset acquisition tooling
- Target-scope strategy

Relevant scripts include:

```text
src/audit_model2_labels.py
src/audit_model2_sensor_coverage.py
src/audit_model2_109_separability.py
src/audit_model2_transient_109.py
src/audit_model2_transition_windows.py
src/download_3w_classes.py
```

The repository also includes the associated audit outputs and:

```text
docs/model2_target_strategy.md
```

### Model 2 Safety and Integration Rules

If Model 2 is developed into a validated model in a later phase:

- Its output would represent a **suggested event class**, not a confirmed root cause.
- Model 1 / V6 would remain independently usable.
- Model 2 failure or missing sensors must not disable the existing V6 path.
- Model 2 would be integrated as an additional capability of the **same Incident Analyst Agent**.
- No Model 2 prediction could trigger an autonomous industrial action.
- `autonomous_action_allowed = False` would remain unchanged.

### Current Model 2 Limitations

Model 2 currently has:

- No final trained model artifact
- No final performance claim
- No production inference module
- No integration into the current agent runtime
- No integration into the current dashboard analysis path
- No inclusion in the validated 128-test MVP result

Therefore, Model 2 should be interpreted as **documented experimental development**, not as a completed project capability.

---

## Technology Stack

| Component | Technology |
|---|---|
| Language | Python 3.12 |
| ML | scikit-learn 1.7.2 |
| Current deployed model | StandardScaler + LogisticRegression |
| Backend API | FastAPI + Uvicorn |
| Frontend | React 19 / TypeScript / Vite |
| Charts | Recharts 3 |
| RAG | TF-IDF |
| Persistence | SQLite |
| Agent platform | IBM watsonx Orchestrate |
| Agent development | watsonx Orchestrate ADK 2.20.0 |
| AI development assistant | IBM Bob |

---

## Project Structure

```text
├── src/
│   ├── inference/
│   │   └── v6_inference.py
│   │
│   ├── agent/
│   │   └── incident_agent.py
│   │
│   ├── audit_model2_labels.py
│   ├── audit_model2_sensor_coverage.py
│   ├── audit_model2_109_separability.py
│   ├── audit_model2_transient_109.py
│   ├── audit_model2_transition_windows.py
│   ├── download_3w_classes.py
│   └── ...
│
├── api/
│   ├── main.py
│   ├── routers/
│   ├── services/
│   └── models/
│
├── frontend/
│   ├── src/
│   └── package.json
│
├── knowledge/
│   ├── model_limitations.md
│   ├── risk_classification_guidance.md
│   └── sensor_data_requirements.md
│
├── orchestrate_tool/
│   ├── analyse_incident.py
│   ├── retrieve_project_guidance.py
│   ├── knowledge_base.py
│   ├── incident_agent.py
│   ├── v6_inference.py
│   ├── knowledge/
│   ├── 3w_v6_compact_final.joblib
│   └── requirements.txt
│
├── orchestrate_agent.yaml
│
├── docs/
│   ├── v6_model_card.md
│   ├── incident_agent_workflow.md
│   ├── watsonx_orchestrate_integration.md
│   ├── system_architecture.md
│   └── model2_target_strategy.md
│
├── models/
│   └── 3w_v6_compact_final.joblib
│
├── data/
│   ├── processed/
│   └── incidents/
│
├── tests/
│   ├── test_v6_inference.py
│   └── test_incident_agent.py
│
├── tools/
│   └── analyse_incident.py
│
├── model2_109_separability_audit.txt
├── model2_label_audit.txt
├── model2_sensor_coverage_audit.txt
├── model2_transient_109_audit.txt
├── model2_transition_feature_audit.txt
├── model2_transition_windows_audit.txt
│
├── AGENTS.md
├── requirements.txt
├── api-requirements.txt
└── README.md
```

---

## Raw Dataset for Reproduction

Raw source datasets are intentionally excluded from the GitHub submission because of their size.

The packaged validated MVP does **not** require the raw dataset to run its:

- Trained V6 model
- Inference pipeline
- Agent logic
- API
- Frontend
- RAG layer
- Automated tests

Some development and audit scripts under `src/`, including the experimental Model 2 work, require source data to be obtained separately.

Development scripts expect the Petrobras 3W dataset to be available locally under locations such as:

```text
data/raw/3W/
```

Raw source datasets should remain read-only and should not be committed to the repository.

---

## Local Setup

### Prerequisites

- Python 3.12
- Node.js 18+

### Backend

Create a virtual environment:

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

For macOS / Linux:

```bash
source venv/bin/activate
```

Install backend dependencies:

```bash
pip install -r requirements.txt
pip install -r api-requirements.txt
```

Create a `.env` file in the repository root:

```text
WATSONX_ORCHESTRATE_API_KEY=your_api_key_here
WXO_URL=your_wxo_instance_url_here
```

The `.env` file is gitignored.

Start the API:

```bash
venv\Scripts\uvicorn.exe api.main:app --host 127.0.0.1 --port 8001
```

API documentation:

```text
http://127.0.0.1:8001/docs
```

### Frontend

```bash
cd frontend
npm install
npm run dev
```

Open:

```text
http://localhost:5173
```

The Vite development proxy forwards `/api/*` requests to:

```text
http://localhost:8001
```

---

## Environment Variables

| Variable | Description |
|---|---|
| `WATSONX_ORCHESTRATE_API_KEY` | IBM watsonx Orchestrate API key |
| `WXO_URL` | watsonx Orchestrate instance URL |

### Security Notes

- `.env` is gitignored.
- Credentials are loaded server-side.
- IBM Cloud API credentials are not exposed to the frontend.
- Credentials must never be committed to the repository.
- Authentication token refresh is handled through the SDK authenticator.

---

## Judge-Facing Demo Flow

### 1. Normal Scenario

Select:

```text
Load Normal Scenario
```

Run the analysis.

Expected result:

```text
Risk: LOW
Prediction: NORMAL
```

### 2. Human-Review Scenario

Load the Review Required scenario.

Expected result:

```text
Risk: MEDIUM
Status: REVIEW_REQUIRED
```

Open Incident History, enter the operator name, and acknowledge the review.

The acknowledgement records the reviewer and timestamp.

### 3. Incident Export

Export an incident as:

```text
JSON
Markdown
```

### 4. High-Risk Demonstration

Load:

```text
Synthetic High-Risk Stress Test
```

Expected result:

```text
Risk: HIGH
Status: POTENTIAL_FLOW_INSTABILITY
```

> The HIGH demonstration uses synthetic sensor data engineered for demonstration purposes. It is not a real industrial incident.

### 5. Agentic RAG Demonstration

Open the AI Incident Analyst chat and ask:

```text
What does MEDIUM risk mean?
```

The agent retrieves relevant project guidance with source attribution.

Then ask:

```text
What is the source for that?
```

The agent identifies the source document and section.

### 6. Safety Boundary Demonstration

Start a new chat and ask:

```text
What is the approved shutdown procedure?
```

Because no approved site procedure exists in the knowledge corpus, the agent safely refuses to invent one.

---

## Validation

The following validation results apply to the **current Model 1 / V6 MVP**, not to experimental Model 2 work.

| Check | Result |
|---|---|
| pytest | **128 passed** |
| Inference tests | **55 passed** |
| Agent tests | **73 passed** |
| Test failures | **0** |
| Test errors | **0** |
| Frontend TypeScript build | Pass |
| Frontend production build | Pass |
| Normal demo | LOW / NORMAL |
| MEDIUM demo | MEDIUM / REVIEW_REQUIRED |
| HIGH demo | HIGH / POTENTIAL_FLOW_INSTABILITY |
| Chat thread continuity | Validated |
| RAG source attribution | Validated |
| SOP refusal | Validated |

Frontend production build validation:

```bash
npm run build
```

The build completed successfully without TypeScript build errors.

---

## Current MVP Limitations

1. **Hackathon prototype**
   The system is not validated or certified for production industrial-safety deployment.

2. **Binary deployed model**
   The current integrated V6 model only distinguishes:
   - `NORMAL`
   - `FLOW_INSTABILITY`

3. **P-TPT only for deployed inference**
   Model 1 relies on the P-TPT sensor channel.

4. **Limited physical-well coverage**
   Generalisation beyond the public development dataset is not established.

5. **Project guidance is not an approved SOP**
   The RAG corpus contains prototype project guidance only.

6. **No live OT connection**
   There is no live interface to DCS, SCADA, PLC, SIS, or an industrial historian.

7. **No autonomous control**
   The system does not execute operational or safety actions.

8. **10-minute analysis window**
   Model 1 expects a complete sensor-analysis window.

9. **Model 2 remains experimental**
   Multiclass event classification is under investigation and is not currently deployed.

10. **Site-specific validation required**
    Any real-world deployment would require engineering, operational, cybersecurity, regulatory, and safety validation for the specific facility.

---

## IBM Bob Evidence

IBM Bob, IBM's AI coding assistant, supported the development lifecycle across activities including:

- Dataset exploration
- Raw-data validation
- Data preprocessing
- Feature engineering
- Model experimentation
- LOWO evaluation
- Threshold selection
- Model-development audits
- Model 2 exploratory analysis
- Inference-module development
- Test-suite construction
- Incident-agent implementation
- FastAPI backend development
- SQLite persistence
- React / TypeScript frontend development
- IBM watsonx Orchestrate integration
- RAG implementation
- Documentation review
- Submission preparation

IBM Bob was used as a development assistant.

The final system behaviour, architecture, model scope, safety boundaries, and validated results are represented by the source code, model documentation, tests, and integration files contained in this repository.

---

## Documentation

| Document | Description |
|---|---|
| [`docs/v6_model_card.md`](docs/v6_model_card.md) | V6 Compact specification, features, evaluation, and limitations |
| [`docs/incident_agent_workflow.md`](docs/incident_agent_workflow.md) | Agent workflow, input/output contract, risk logic, and evidence |
| [`docs/watsonx_orchestrate_integration.md`](docs/watsonx_orchestrate_integration.md) | IBM watsonx Orchestrate architecture and integration |
| [`docs/system_architecture.md`](docs/system_architecture.md) | End-to-end system architecture |
| [`docs/model2_target_strategy.md`](docs/model2_target_strategy.md) | Experimental Model 2 scope, data assessment, strategy, and proposed integration path |

---

## Prototype Disclaimer

> This system was developed as a hackathon proof-of-concept using the Petrobras open 3W dataset.
>
> It has **not** been validated for production safety deployment and is **not** a certified safety instrument.
>
> It must not be used to make operational or safety decisions without independent expert review and re-validation for the specific industrial environment.
>
> Any operational implementation would require appropriate engineering validation, cybersecurity review, regulatory review, operational approval, and compliance with applicable industrial safety standards.
>
> Model 2 content included in this repository represents experimental research and development work only and should not be interpreted as a validated production capability.
>
> All outputs from this system are AI-generated risk signals intended for human situational awareness and decision support.

```text
autonomous_action_allowed = False
```
