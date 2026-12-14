# System Architecture

**AI-Powered Predictive Maintenance & OT Incident Analyst Agent**\
Energy & Safety — Hackathon MVP

---

## Architecture Diagram

```mermaid
flowchart TD
    OP[Human operator] --> UI[React dashboard]
    UI -->|POST /api/analyse| API[FastAPI]
    UI -->|GET /api/demo/:scenario_id| FIX[Deterministic demo inputs]
    FIX -->|Populate form| UI
    API -->|Samples and context| A
    subgraph IA[Incident Analyst Agent]
        A[Validate input] --> M1[Model 1 - V6 Compact]
        M1 --> C[Predictive Assessment, alarm context and human review]
        C -->|Completed assessment| R[Assemble response]
        C -.->|Optional window context| M2[Model 2 - Sensor Diagnostic Evidence]
        M2 -.->|Separate diagnostic section| R
    end
    R --> OUT[FastAPI response validation]
    OUT -->|Incident fields only| DB[(SQLite)]
    OUT -->|After incident save| PANEL[React ResultPanel]
    PANEL --> OP
    UI -->|POST /api/chat| CHAT[FastAPI chat service]
    CHAT --> WX[watsonx Orchestrate native agent]
    WX -->|Tool| TOOL[Packaged V6 incident analysis]
    WX -->|Tool| RAG[TF-IDF project guidance]
    TOOL --> WX
    RAG --> WX
    WX -->|Reply and thread via FastAPI| UI
```

The dashboard invokes one local agent for analysis. A separate chat request
can invoke packaged Orchestrate tools. Chat does not run during an analysis
submission. All outputs support human review. There is no control-system path.

## Component Summary

### Frontend — React / TypeScript / Vite

| Component | Description |
|---|---|
| Analysis Form | Accepts P-TPT samples and optional context; submits to `POST /api/analyse` |
| Demo Scenarios | Loads deterministic Normal / MEDIUM / HIGH scenarios (one click) |
| ResultPanel | Displays Predictive Assessment, optional Sensor Diagnostic Evidence, review and recommendations |
| SensorChart | Recharts visualisation of the P-TPT sensor window |
| AI Incident Analyst Chat | Multi-turn conversational interface via `POST /api/chat` |
| Starter Prompts | Pre-defined questions to demonstrate chat capabilities |
| New Chat | Discards thread state, starts a fresh Orchestrate thread |
| Incident History | SQLite-backed list of all analyses; supports acknowledgement |
| Human Review Acknowledgement | Records reviewer name and timestamp (audit only) |
| JSON / Markdown Export | Downloads a single incident record |

Vite proxy: `/api → http://localhost:8001` (no CORS config required in browser)

---

### Live sensor diagnostic evidence

Loading a demo supplies an optional `diagnostic_scenario_id`. Clicking Analyse
sends it with the existing pressure samples in the same `POST /api/analyse`.
The server checks the identifier and all 600 values against its fixture.
Only verified demos receive a one-second grid starting at 2000-01-01T00:00:00Z.
This clock is illustrative. No history or additional measurements are generated.
Editing samples or the well ID clears the association in the form.

The same Incident Analyst Agent completes Model 1 prediction first. Its optional
Model 2 output appears as `diagnostic_evidence` in the live response. The results
panel separates Sensor Diagnostic Evidence from Predictive Assessment. Limited
or insufficient evidence describes measurement support only. It cannot change
risk, prediction, review or actions. Manual requests retain the original response
and display. Incident history and exports do not store the supplementary section.

This is decision support only. Both sections enforce
`autonomous_action_allowed = False`. Consequential actions require authorized
human review.

### Backend — FastAPI

| Endpoint | Description |
|---|---|
| `POST /api/analyse` | Runs the Incident Analyst Agent and saves the incident. Optional diagnostics appear in the live response only. |
| `POST /api/chat` | Forwards message to Orchestrate agent; returns reply + `thread_id` |
| `GET /api/incidents` | Returns all incident records newest-first |
| `GET /api/incidents/{id}/export` | Returns incident as JSON or Markdown attachment |
| `POST /api/incidents/{id}/acknowledge-review` | Records human reviewer name + timestamp |
| `GET /api/demo/{scenario_id}` | Returns pre-configured demo scenario payload |

---

### ML Inference — V6 Compact

| Property | Value |
|---|---|
| Algorithm | StandardScaler + LogisticRegression |
| Features | 8 P-TPT temporal-fluctuation features (std, MAD, peak-to-peak, IQR, step statistics) |
| Input | 10-minute window (≥ 60, ideally 600 samples at 1 Hz) |
| Output | `NORMAL` / `FLOW_INSTABILITY`, risk probability [0, 1] |
| Classification threshold | 0.50 |
| Artefact | `models/3w_v6_compact_final.joblib` |
| Minimum samples | 60 (raises `InferenceInputError` if fewer) |

---

### Incident Analysis Agent — `src/agent/incident_agent.py`

Applies contextual risk classification on top of the ML signal:

1. Validate payload (`AgentInputError` if malformed)
2. Run V6 Compact inference → `model_prediction`, `risk_probability`
3. Check alarm relevance (keyword-based, non-authoritative)
4. Classify risk (LOW / MEDIUM / HIGH) based on model signal + context
5. Assemble tagged evidence (`[ML]` first, then `[CONTEXT]`)
6. Produce human-only recommended actions appropriate to risk level
7. Build plain-language summary
8. When the Python caller supplies [window context](incident_agent_workflow.md#optional-window-evidence),
   the same agent attaches Model 2 sensor diagnostics after completing Model 1
   classification. Evidence cannot change risk, confidence or review requirements.
   Predictive Model 2 research remains suspended. Consequential actions require
   authorized human review.
9. Return result dict with `autonomous_action_allowed = False` (always)

---

### watsonx Orchestrate Agent — `energy_safety_incident_agent`

| Property | Value |
|---|---|
| Kind | native |
| Style | react_core |
| Tools | `analyse_incident`, `retrieve_project_guidance` |
| Agent spec | `orchestrate_agent.yaml` |

The agent uses a `react_core` reasoning loop to decide which tool to call based on the
user message. It presents structured results for incident queries and source-attributed
retrieval for knowledge questions. The instructions prohibit autonomous OT actions. Neither tool has a control interface.

---

### TF-IDF Knowledge Base — `orchestrate_tool/knowledge_base.py`

| Property | Value |
|---|---|
| Retrieval method | TF-IDF cosine similarity (scikit-learn, deterministic) |
| Corpus | 3 prototype project Markdown documents |
| Chunking | By Markdown heading (`##` / `###`) |
| Minimum score | 0.10 |
| Maximum excerpt | 300 characters |
| SOP safeguard | Regex-based — SOP/procedure queries return `NO_RELEVANT_GUIDANCE` |
| Domain guard | Off-domain queries without project vocabulary return `NO_RELEVANT_GUIDANCE` |
| External calls | None |

---

### Persistence — SQLite

Database: `data/incidents/incidents.db`\
Table: `incidents`

Fields stored per incident: incident ID, timestamp, well ID, sensor window statistics,
model prediction, risk probability, risk level, incident status, evidence, recommended
actions, summary, review flags, reviewer name, reviewed_at. `autonomous_action_allowed`
is stored as an integer `0` and validated on read — any non-zero value raises
`IncidentStoreError` (data integrity guard).

---

## IBM Design Dimension Mapping

This section maps the system to the IBM agentic AI design dimensions.

### Input / Perception

| Input | Source |
|---|---|
| P-TPT sensor window | Operator submits via Analysis Form or Demo Scenario |
| Well ID, alarm text, maintenance context, operator note | Optional fields in Analysis Form |
| Natural-language chat message | AI Incident Analyst Chat |

### Reasoning / Planning

The `energy_safety_incident_agent` uses a `react_core` reasoning loop:

- Determines whether the user is requesting incident analysis (→ `analyse_incident`) or
  knowledge retrieval (→ `retrieve_project_guidance`)
- Assembles evidence from tool outputs
- Chooses whether to call one or both tools
- Presents structured results with clear risk level and recommended actions

The incident analysis logic applies deterministic risk classification on top of the ML
signal, integrating alarm relevance and operator context.

### Memory / Knowledge

| Memory type | Implementation |
|---|---|
| Short-term / working memory | Orchestrate conversation thread (`thread_id`) |
| Incident records (separate from chat) | SQLite incident history without Model 2 diagnostics |
| Project knowledge | TF-IDF RAG over prototype corpus documents |

The RAG corpus is **not** general knowledge — it is scoped to three prototype project
guidance documents. No facility-specific SOPs are stored.

### Tools / External Interfaces

| Tool | Interface | Type |
|---|---|---|
| `analyse_incident` | Orchestrate Python tool | READ_ONLY — ML inference + risk classification |
| `retrieve_project_guidance` | Orchestrate Python tool | READ_ONLY — TF-IDF retrieval |
| FastAPI backend | HTTP REST | Structured analysis + persistence |
| Vite dev proxy | HTTP forward `/api → :8001` | No external network |

SQLite is local. Only the chat path needs the external Orchestrate service.
There is no live sensor feed or control interface.

### Action / Output

| Output | Description |
|---|---|
| Risk level (LOW / MEDIUM / HIGH) | Primary decision-support signal |
| Model prediction + probability | Traceable ML evidence |
| Sensor Diagnostic Evidence | Optional quality, history, limitations and provenance in live results |
| Tagged evidence list | `[ML]` and `[CONTEXT]` items |
| Recommended actions | Human-only — no autonomous commands |
| Plain-language summary | Operator-readable explanation |
| Agent chat reply | Natural-language answer with source attribution |
| Incident record | Persistent audit entry in SQLite |
| JSON / Markdown export | Downloadable incident report |

### Human-in-the-Loop

| HITL mechanism | Implementation |
|---|---|
| MEDIUM / HIGH trigger | `human_review_required = True` surfaced in dashboard |
| Acknowledgement | Operator submits name; `reviewed_by` + `reviewed_at` persisted |
| No autonomous action | `autonomous_action_allowed = False` — hard-coded at every layer |
| Recommended actions | Phrased as human recommendations, not system commands |
| Consequential decisions | Explicitly deferred to authorised operators and safety engineers |

### Governance / Explainability

| Governance property | Implementation |
|---|---|
| Evidence traceability | Every result contains tagged `[ML]` and `[CONTEXT]` evidence |
| RAG source attribution | `source_id`, title, section, score per retrieval result |
| Corpus disclaimer | Always present — clearly labels guidance as prototype only |
| Audit history | SQLite incident records with review acknowledgement metadata |
| Acknowledgement audit | Reviewer name + timestamp persisted |
| SOP refusal | Safe refusal for site procedure queries |
| Credential security | API key stays server-side; no key in frontend or logs |
| Prototype labelling | All outputs and documentation state hackathon MVP status |

---

> **Prototype disclaimer:** This system was developed as a hackathon proof-of-concept on
> the Petrobras open 3W dataset. Model 1 used eight wells for binary classification.
> Model 2 research is documented [separately](model2_diagnostics.md). It has not been validated for production safety deployment and is not a certified
> safety instrument. `autonomous_action_allowed` is always `False`.
