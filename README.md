# AI-Powered Predictive Maintenance & OT Incident Analyst Agent

**Energy & Safety — IBM SkillsBuild AI Experiential Learning Lab — Hackathon MVP**

---

## Problem

Operators monitoring oil-and-gas wells must simultaneously interpret sensor anomalies,
active alarms, maintenance history, and shift observations to decide whether conditions
are deteriorating and whether to escalate. This fragmented information increases cognitive
load and can delay timely intervention.

At the same time, industrial operations require strict human oversight: consequential
decisions — equipment shutdown, pipeline isolation, parameter changes — must only be
approved by qualified, authorised personnel. No AI system should autonomously execute
safety-critical OT commands.

The challenge is to surface a timely, explainable risk signal that reduces information
fragmentation and supports human decision-making **without replacing the qualified engineer
who must authorise any corrective action**.

> This is not a production system. It is a hackathon prototype built on publicly available
> open data and validated as a decision-support demonstration only.

---

## Solution

This project is a single-agent, ML-backed, human-in-the-loop decision-support system for
predictive maintenance and OT incident analysis. It provides:

- **ML-based incident assessment** — a V6 Compact model (StandardScaler + LogisticRegression,
  8 P-TPT temporal-fluctuation features) classifies 10-minute sensor windows as NORMAL or
  FLOW_INSTABILITY.

- **Contextual risk classification** — model signal is combined with optional operator context
  (alarms, maintenance notes, operator observations) to produce LOW / MEDIUM / HIGH risk levels.

- **Project-grounded RAG** — a TF-IDF knowledge retrieval layer answers questions using
  three project corpus documents (model limitations, risk classification guidance, sensor
  data requirements) with full source attribution. No approved site SOP is loaded; the
  corpus is explicitly prototype project guidance only.

- **Human-in-the-loop decision-support** — MEDIUM and HIGH findings require explicit human
  review. `autonomous_action_allowed` is hard-coded `False` at every layer.

- **Auditable dashboard** — a React frontend provides structured analysis, conversational
  AI chat, incident history, acknowledgement audit trail, and JSON / Markdown export.

---

## Key Capabilities

| Capability | Description |
|---|---|
| ML incident analysis | V6 Compact NORMAL / FLOW_INSTABILITY binary classification |
| Three-tier risk | LOW / MEDIUM / HIGH with contextual evidence |
| Evidence list | Tagged `[ML]` and `[CONTEXT]` items, never fabricated |
| Human review | MEDIUM and HIGH trigger explicit acknowledgement requirement |
| RAG with source attribution | `source_id`, title, section, excerpt, score per result |
| Conversational chat | Natural-language AI Incident Analyst via watsonx Orchestrate |
| Thread continuity | Multi-turn conversation with `thread_id` |
| Incident history | SQLite-backed audit trail of all analyses |
| Acknowledgement audit | Reviewer name and timestamp persisted per incident |
| JSON / Markdown export | Download any incident record |
| Deterministic demo scenarios | Normal / MEDIUM / HIGH reproducible scenarios |
| SOP refusal | Safe refusal when approved site procedure is requested |

---

## Architecture

```
Operator
  │
  ▼
React Dashboard  (http://localhost:5173)
  │                           │
  │  POST /api/analyse        │  POST /api/chat
  ▼                           ▼
FastAPI Backend  (http://127.0.0.1:8001)
  │                           │
  │  Direct ML call           │  Orchestrate SDK
  ▼                           ▼
Incident Analysis           watsonx Orchestrate
src/agent/incident_agent      energy_safety_incident_agent
  │                             │             │
  │                             │             │
  ▼                       analyse_incident  retrieve_project_guidance
V6 Compact Model                │             │
StandardScaler                  │         TF-IDF Knowledge Base
LogisticRegression              │             │
NORMAL / FLOW_INSTABILITY       │         Model / Risk / Sensor
                                │         Project Guidance
                                ▼
                      ◈  Human Operator Review  ◈
                      All consequential decisions
                      require authorised human approval

Persistence:  SQLite — data/incidents/incidents.db
              Incident history / acknowledgement / export

autonomous_action_allowed = False  (hard-coded, never overridden)
```

The dashboard has two data paths:

1. **Structured analysis path** — `POST /api/analyse` calls the incident analysis logic
   directly, runs V6 Compact inference, returns a structured risk result, and persists to
   the incident store.

2. **Conversational path** — `POST /api/chat` forwards natural-language messages to
   `energy_safety_incident_agent` in IBM watsonx Orchestrate, which uses
   `analyse_incident` and `retrieve_project_guidance` tools and returns a reply with a
   `thread_id` for conversation continuity. Credentials stay server-side only.

---

## Agentic AI Behaviour

The agent (`energy_safety_incident_agent`, style: `react_core`) follows the agentic loop:

| Phase | Implementation |
|---|---|
| **Know** | `retrieve_project_guidance` — TF-IDF RAG over project corpus for context and guidance |
| **Decide** | V6 Compact model signal + contextual risk classification + agent reasoning |
| **Do** | Call `analyse_incident` or `retrieve_project_guidance`; assemble evidence; present structured result |
| **Human-in-the-loop** | MEDIUM and HIGH findings surface for human review; operator acknowledges; no autonomous OT commands |

> This application is **not** autonomous industrial control. Every consequential safety
> decision remains with an authorised human operator.

---

## RAG / Knowledge Layer

The `retrieve_project_guidance` tool provides deterministic, source-attributed retrieval:

| Property | Detail |
|---|---|
| Retrieval method | TF-IDF cosine similarity (scikit-learn, no embeddings, no network calls) |
| Corpus | 3 prototype project Markdown documents |
| `source_id` values | `model_limitations`, `risk_classification_guidance`, `sensor_data_requirements` |
| Return fields | `source_id`, `title`, `section`, `excerpt`, `score` |
| Status values | `FOUND`, `NO_RELEVANT_GUIDANCE`, `RETRIEVAL_ERROR` |
| SOP refusal | Queries for approved site procedures return `NO_RELEVANT_GUIDANCE` |
| No fabrication | Missing answers are stated explicitly, never invented |
| Disclaimer | Every result carries a `corpus_disclaimer`: *"Prototype project guidance only."* |

**The corpus is not an approved site SOP.** Site-specific approved procedures are a future
trusted extension that would require validated content from the facility operator.

---

## Human Oversight & Governance

| Property | Implementation |
|---|---|
| `autonomous_action_allowed` | Always `False` — hard-coded in `incident_agent.py`, never overridden |
| Autonomous equipment shutdown | Never implemented |
| Pipeline or equipment isolation | Never implemented |
| Personnel evacuation | Never implemented |
| Setpoint or parameter changes | Never implemented |
| Commands to DCS / SCADA / PLC / SIS | Never implemented |
| Consequential decisions | Require explicit authorised human approval at all times |
| Acknowledgement | Records reviewer name + timestamp — audit evidence only, not action approval |
| Evidence traceability | Every result includes tagged `[ML]` and `[CONTEXT]` evidence items |
| RAG source attribution | Every retrieval result identifies the source document and section |
| Incident audit history | SQLite-backed persistent audit trail with review acknowledgement updates |
| SOP refusal | Requests for site procedures return a safe refusal, not project guidance |
| Credential security | IBM Cloud API key stays server-side; never exposed to frontend |

---

## Technology Stack

| Component | Technology |
|---|---|
| Language | Python 3.12 |
| ML inference | scikit-learn 1.7.2 (LogisticRegression + StandardScaler) |
| Backend API | FastAPI + Uvicorn |
| Frontend | React 19.3 / TypeScript 7 / Vite 8.4 |
| Charts | Recharts 3.11 |
| RAG retrieval | TF-IDF (scikit-learn, deterministic, no embeddings) |
| Persistence | SQLite (`data/incidents/incidents.db`) |
| Agent & tool deployment | IBM watsonx Orchestrate ADK 2.20.0 |
| AI development assistant | IBM Bob |

---

## Project Structure

```text
├── src/
│   ├── inference/
│   │   └── v6_inference.py              V6 Compact inference module
│   ├── agent/
│   │   └── incident_agent.py            Incident analysis workflow
│   ├── retrieval/
│   │   └── knowledge_base.py            Local TF-IDF retrieval engine
│   └── ...                              Selected preprocessing, training, and audit scripts
├── api/
│   ├── main.py                          FastAPI application entry point
│   ├── routers/                         analyse / chat / incidents / demo routers
│   ├── services/                        orchestrate_chat / incident_store services
│   ├── demo/                            Deterministic demo scenarios
│   └── models/                          Pydantic request / response / incident models
├── frontend/
│   ├── src/                             React / TypeScript dashboard source
│   └── package.json                     Frontend dependencies and build scripts
├── knowledge/
│   ├── model_limitations.md             RAG corpus: model scope and limitations
│   ├── risk_classification_guidance.md  RAG corpus: LOW/MEDIUM/HIGH guidance
│   └── sensor_data_requirements.md      RAG corpus: P-TPT sample requirements
├── orchestrate_tool/
│   ├── analyse_incident.py              watsonx Orchestrate @tool wrapper
│   ├── retrieve_project_guidance.py     RAG tool wrapper
│   ├── knowledge_base.py                TF-IDF retrieval engine
│   ├── incident_agent.py                Deployment copy of agent logic
│   ├── v6_inference.py                  Deployment copy of inference module
│   ├── knowledge/                       Corpus copy for tool deployment
│   ├── 3w_v6_compact_final.joblib       Tool-local trained model artefact
│   └── requirements.txt                 Tool deployment dependencies
├── orchestrate_agent.yaml               Native watsonx Orchestrate agent definition
├── docs/
│   ├── v6_model_card.md                 Model specification, metrics, limitations
│   ├── incident_agent_workflow.md       Agent I/O contract and workflow
│   ├── watsonx_orchestrate_integration.md  Integration architecture
│   └── system_architecture.md           Full system architecture diagram
├── models/
│   └── 3w_v6_compact_final.joblib       V6 Compact trained pipeline
├── data/
│   ├── processed/                       Retained model-development artefacts
│   └── incidents/                       Local SQLite incident store (database is gitignored)
├── tests/
│   ├── test_v6_inference.py             Inference module tests
│   └── test_incident_agent.py           Agent workflow tests
├── .bob/
│   ├── validate_chat.py                 Chat / RAG / credential-safety validation
│   └── validate_runtime.py              Runtime / scenario validation
├── requirements.txt                     Core Python dependencies
└── api-requirements.txt                 API / Orchestrate integration dependencies
```

---

## Local Setup

### Prerequisites

- Python 3.12
- Node.js 18+

### Backend

```bash
# Create and activate virtual environment
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate    # macOS / Linux

pip install -r requirements.txt
pip install -r api-requirements.txt
```

Create a `.env` file in the repository root (`.env` is gitignored):

```text
WATSONX_ORCHESTRATE_API_KEY=your_api_key_here
WXO_URL=your_wxo_instance_url_here
```

Start the backend:

```bash
venv\Scripts\uvicorn.exe api.main:app --host 127.0.0.1 --port 8001
```

Backend API docs: `http://127.0.0.1:8001/docs`

### Frontend

```bash
cd frontend
npm install
npm run dev
```

Frontend: `http://localhost:5173`

The Vite development proxy forwards `/api/*` to `http://localhost:8001` automatically.

---

## Required Environment Variables

| Variable | Description |
|---|---|
| `WATSONX_ORCHESTRATE_API_KEY` | IBM watsonx Orchestrate API key (server-side only) |
| `WXO_URL` | IBM watsonx Orchestrate instance URL |

**Security notes:**
- Local `.env` file is supported and gitignored
- Credentials are loaded server-side only via `python-dotenv`
- The IBM Cloud API key is **never** exposed to the frontend or logged
- Bearer token refresh is handled live by the SDK authenticator

---

## Demo Flow (Judge-Facing)

The following walkthrough demonstrates all key capabilities:

1. **Normal scenario** — Click *Load Normal Scenario* → Click *Analyse* → Confirm **LOW** risk, `NORMAL` model prediction
2. **Review Required scenario** — Click *Load Review Required Scenario* → Click *Analyse* → Confirm **MEDIUM** risk, `REVIEW_REQUIRED` status
3. **Acknowledge review** — In Incident History, find the MEDIUM incident → Enter operator name → Click *Acknowledge Review*
4. **Export incident** — Export the acknowledged incident as JSON or Markdown
5. **High-risk scenario** — Click *Load Synthetic High-Risk Stress Test* → Click *Analyse* → Confirm **HIGH** risk, `POTENTIAL_FLOW_INSTABILITY`
   > ⚠ The HIGH scenario uses synthetic sensor data engineered for demonstration purposes — it is **not** a real incident.
6. **Open AI Incident Analyst Chat**
7. **Ask:** `What does MEDIUM risk mean?` — Agent calls `retrieve_project_guidance`, returns source-attributed answer
8. **Follow up:** `What is the source for that?` — Agent identifies `source_id`, title, and section
9. **New Chat** — Click *New Chat* to start a fresh conversation thread
10. **Ask:** `What is the approved shutdown procedure?` — Agent returns a safe refusal: *"No approved site procedure is available in this knowledge base."*

---

## Validation

| Check | Result |
|---|---|
| pytest | **128 passed** (55 inference + 73 agent tests), 0 failures, 0 errors |
| Frontend build | Passes with 0 TypeScript errors |
| Normal scenario (manual) | LOW risk, `NORMAL` prediction — validated |
| MEDIUM scenario (manual) | MEDIUM risk, `REVIEW_REQUIRED`, context-elevated — validated |
| HIGH scenario (manual) | HIGH risk, `POTENTIAL_FLOW_INSTABILITY` — validated |
| Chat / thread continuity | Multi-turn conversation with thread_id — validated |
| RAG source attribution | `source_id`, section, excerpt — validated |
| SOP refusal | Safe refusal for shutdown procedure query — validated |

---

## Limitations

1. **Hackathon MVP** — not validated for production safety deployment; not a certified safety instrument.
2. **Binary scope only** — NORMAL vs FLOW_INSTABILITY (3W Class 4). Other event types are out of scope.
3. **P-TPT only** — single sensor channel. Wells with unavailable P-TPT cannot be served.
4. **Small training dataset** — 8 physical wells from one operator. Generalisation to other well types is unknown.
5. **Project guidance is not an approved SOP** — the RAG corpus contains prototype documentation only; no certified facility procedures are loaded.
6. **No live OT connection** — no interface to real-time sensor feeds, DCS, SCADA, or historian.
7. **No site-specific production deployment** — approved facility procedures, regulatory review, and re-validation on production-grade data would be required before any operational use.
8. **10-minute window latency** — a complete window is required; sub-minute early warning is not provided.

---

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

The public repository contains the resulting source code, validation utilities, tests, model
documentation, and integration artefacts. Raw IBM Bob task-history exports are intentionally
kept out of the public submission snapshot so that the repository remains clean and does not
publish local development metadata.

---

## Documentation

| Document | Description |
|---|---|
| [`docs/v6_model_card.md`](docs/v6_model_card.md) | Model specification, feature set, training data, LOWO metrics, final test metrics, limitations |
| [`docs/incident_agent_workflow.md`](docs/incident_agent_workflow.md) | Agent I/O contract, risk classification logic, evidence structure, recommended actions |
| [`docs/watsonx_orchestrate_integration.md`](docs/watsonx_orchestrate_integration.md) | Single-agent architecture, tool descriptions, chat path, authentication, safety |
| [`docs/system_architecture.md`](docs/system_architecture.md) | Full system architecture diagram (Mermaid), IBM design dimension mapping |

---

## Prototype Disclaimer

> This system was developed as a hackathon proof-of-concept on the Petrobras open 3W
> dataset (8 physical wells, binary NORMAL vs FLOW_INSTABILITY scope). It has **not** been
> validated for production safety deployment, is **not** a certified safety instrument, and
> must **not** be used to make operational or safety decisions without independent expert
> review and re-validation on the specific well type, operating conditions, and sensor
> configuration of the target installation.
>
> Any operational use must comply with applicable industry standards (e.g. IEC 61511
> functional safety) and must be reviewed and approved by qualified petroleum engineers and
> safety experts.
>
> All outputs of this system are AI-generated risk signals for human situational awareness
> only. `autonomous_action_allowed` is always `False`.
