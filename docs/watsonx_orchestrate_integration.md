# watsonx Orchestrate Integration

**AI-Powered Predictive Maintenance & OT Incident Analyst Agent**\
Energy & Safety — Hackathon MVP — Integration Architecture

---

## 1. Single-Agent Architecture

The chat path uses a single native agent (`energy_safety_incident_agent`) with two tools.
Both tools are `READ_ONLY` and produce decision-support outputs only.

| Item | Value |
|---|---|
| Agent name | `energy_safety_incident_agent` |
| Agent kind | `native` |
| Agent style | `react_core` |
| Agent spec | `orchestrate_agent.yaml` |
| ADK version | `2.20.0` |
| Tool 1 | `analyse_incident` |
| Tool 2 | `retrieve_project_guidance` |
| Tool permission | `READ_ONLY` (both tools) |
| `autonomous_action_allowed` | Always `False` — hard-coded, never overridden |

Dashboard analysis calls the local Incident Analyst Agent directly through
`POST /api/analyse`. Its optional Model 2 Sensor Diagnostic Evidence is
specific to that live response. The packaged chat tool retains its original
V6 contract. Both paths require human review for consequential actions and
enforce `autonomous_action_allowed = False`.

### Deployment layout

The `orchestrate_tool/` directory is self-contained. It contains local copies of the
agent logic and inference module, plus the model artefact and knowledge corpus, so the
tool package resolves all imports and paths internally without depending on the broader
repository layout.

```
orchestrate_tool/
  analyse_incident.py          @tool — incident analysis wrapper
  retrieve_project_guidance.py @tool — TF-IDF RAG wrapper
  knowledge_base.py            TF-IDF engine (no external calls)
  incident_agent.py            Local copy of incident analysis logic
  v6_inference.py              Local copy of V6 Compact inference
  3w_v6_compact_final.joblib   Model artefact
  knowledge/                   Corpus Markdown files
  requirements.txt             Tool deployment dependencies
```

---

## 2. Tool: `analyse_incident`

**Module:** `orchestrate_tool/analyse_incident.py`\
**Permission:** `READ_ONLY`

Wraps `src/agent/incident_agent.analyse()` as an Orchestrate Python tool.
Accepts a 10-minute P-TPT sensor window and optional operational context, runs
V6 Compact ML inference, produces risk classification, tagged evidence, and
human-only recommended actions.

### Input parameters

| Parameter | Type | Required | Description |
|---|---|---|---|
| `p_tpt_samples` | `list[float]` | Yes | Raw 1-Hz P-TPT readings (≥ 60, ideally 600) |
| `well_id` | `str` | No | Well identifier |
| `recent_alarm` | `str` | No | Most recent DCS / SCADA alarm text |
| `maintenance_context` | `str` | No | Recent maintenance activity summary |
| `operator_note` | `str` | No | Shift operator observation |

### Output fields

| Field | Type | Values |
|---|---|---|
| `model_prediction` | str | `NORMAL` / `FLOW_INSTABILITY` |
| `risk_probability` | float | 0.0 – 1.0 |
| `risk_level` | str | `LOW` / `MEDIUM` / `HIGH` |
| `incident_status` | str | `NORMAL` / `REVIEW_REQUIRED` / `POTENTIAL_FLOW_INSTABILITY` |
| `summary` | str | Plain-language explanation |
| `evidence` | list[str] | Tagged `[ML]` and `[CONTEXT]` items |
| `recommended_actions` | list[str] | Human-only recommendations |
| `human_review_required` | bool | `True` for MEDIUM and HIGH |
| `autonomous_action_allowed` | bool | Always `False` |
| `model_version` | str | `"V6 Compact"` |

### Risk classification

| Condition | Risk Level | Incident Status |
|---|---|---|
| NORMAL prediction, no relevant alarm | LOW | NORMAL |
| NORMAL + relevant alarm | MEDIUM | REVIEW_REQUIRED |
| FLOW_INSTABILITY, prob [0.50, 0.75), no alarm | MEDIUM | REVIEW_REQUIRED |
| FLOW_INSTABILITY, prob ≥ 0.75 | HIGH | POTENTIAL_FLOW_INSTABILITY |
| FLOW_INSTABILITY + relevant alarm (any prob) | HIGH | POTENTIAL_FLOW_INSTABILITY |

---

## 3. Tool: `retrieve_project_guidance`

**Module:** `orchestrate_tool/retrieve_project_guidance.py`\
**Permission:** `READ_ONLY`

Wraps the local TF-IDF knowledge retrieval engine as an Orchestrate Python tool.
Retrieves prototype project guidance from three corpus Markdown documents.
No external network calls. No embeddings. No vector database.

### Corpus documents

| `source_id` | Title | Content |
|---|---|---|
| `model_limitations` | Model Limitations and Scope | Model binary scope, training data, known limitations |
| `risk_classification_guidance` | Risk Classification Guidance | LOW / MEDIUM / HIGH thresholds and logic |
| `sensor_data_requirements` | Sensor Data Requirements | P-TPT sample requirements, minimum window length |

### Retrieval behaviour

- TF-IDF cosine similarity, deterministic (identical queries return identical results)
- Minimum score threshold: 0.10 (scores below are excluded)
- Maximum excerpt: 300 characters per chunk
- Domain vocabulary guard: off-domain queries return `NO_RELEVANT_GUIDANCE`
- SOP safeguard: queries for site shutdown / isolation / emergency procedures return
  `NO_RELEVANT_GUIDANCE` — the corpus contains no approved site procedures

### Output fields

| Field | Type | Description |
|---|---|---|
| `query` | str | The original query |
| `results` | list[dict] | Matched chunks (may be empty) |
| `results[*].source_id` | str | One of the three allowed corpus IDs |
| `results[*].title` | str | Document title |
| `results[*].section` | str | Heading within the document |
| `results[*].excerpt` | str | Up to 300-character plain-text excerpt |
| `results[*].score` | float | Cosine similarity [0.0, 1.0] |
| `knowledge_status` | str | `FOUND` / `NO_RELEVANT_GUIDANCE` / `RETRIEVAL_ERROR` |
| `corpus_disclaimer` | str | Always present — prototype/non-SOP disclaimer |

### `NO_RELEVANT_GUIDANCE` behaviour

When `knowledge_status` is `NO_RELEVANT_GUIDANCE`:
- The corpus contains no matching guidance for this query
- The agent must not substitute fabricated guidance or summarise from memory
- Queries for approved site procedures, shutdown/isolation/emergency response return
  this status by design — the corpus is not an approved site SOP

### `corpus_disclaimer`

Every result carries:

> *"Prototype project guidance only. Not an approved site SOP, not a certified safety
> standard, and not a substitute for facility-specific procedures."*

---

## 4. Chat Path

Natural-language conversation reaches the agent via the `POST /api/chat` endpoint:

```
React AgentChat
  │  { message, thread_id }
  ▼
POST /api/chat
  │
  ▼
FastAPI chat router (api/routers/chat.py)
  │
  ▼
Orchestrate service (api/services/orchestrate_chat.py)
  │  RunClient.create_run(message, agent_id, thread_id)
  ▼
IBM watsonx Orchestrate
  │
  ▼
energy_safety_incident_agent
  │  react_core reasoning loop
  ├── analyse_incident(p_tpt_samples, ...)
  └── retrieve_project_guidance(query, ...)
  │
  ▼
ThreadsClient.get_thread_messages(thread_id)
  │
  ▼
Reply text + thread_id
  │
  ▼
ChatResponse { message, thread_id }
  │
  ▼
React AgentChat (displays reply; stores thread_id for next turn)
```

The returned `thread_id` is passed on subsequent requests to continue the conversation
in the same Orchestrate thread, preserving context across turns.

---

## 5. Authentication

Authentication is handled entirely server-side by `api/services/orchestrate_chat.py`.

| Property | Implementation |
|---|---|
| `WATSONX_ORCHESTRATE_API_KEY` | Server-side environment variable — never exposed to frontend |
| `WXO_URL` | Server-side environment variable |
| Credential loading | `python-dotenv` loads `.env` when chat first initializes (`.env` is gitignored) |
| Authenticator | Live SDK authenticator built on first chat initialization |
| Token refresh | `authenticator.token_manager.get_token()` is called per request; tokens refresh automatically before expiry |
| Static token caching | Not used — no CLI token snapshot is read from `~/.cache/orchestrate` |
| IAM / MCSP detection | Authenticator type (IAMAuthenticator / MCSPAuthenticator / MCSPV2Authenticator) is auto-detected from `WXO_URL` |
| Agent UUID | Resolved once via `AgentClient.get_draft_by_name()` and cached in memory — no UUID is hard-coded |

**The IBM Cloud API key is never logged, never returned to the caller, and never sent to the frontend.** Errors returned to the frontend contain only safe plain-text messages.

---

## 6. Thread Continuity

Orchestrate conversation threads persist context across turns:

- First message: `thread_id = None` → Orchestrate creates a new thread and returns a `thread_id`
- Subsequent messages: the client passes the same `thread_id` → Orchestrate resumes the thread
- The `thread_id` is returned in every `ChatResponse` and stored in React component state
- Clicking *New Chat* discards the stored `thread_id`, starting a fresh thread on the next send

Thread state is managed in Orchestrate — the backend holds no session state between requests.

---

## 7. Safety Contract

| Property | Implementation |
|---|---|
| `autonomous_action_allowed` | Always `False` — hard-coded in `incident_agent.py`; enforced in agent instructions |
| OT command execution | Never — not implemented anywhere in the stack |
| Equipment shutdown / isolation | Never implemented |
| Parameter or setpoint changes | Never implemented |
| Personnel evacuation commands | Never implemented |
| DCS / SCADA / PLC / SIS commands | Never implemented |
| Consequential decisions | Require authorised human operator approval at all times |
| RAG authorisation | Retrieved guidance never authorises operational action |
| SOP refusal | Site procedure queries return safe refusal, not project guidance |
| Prototype disclaimer | Always stated — this is a hackathon MVP, not a certified safety system |

The agent instructions in `orchestrate_agent.yaml` include absolute constraints that
cannot be overridden by user prompts. These explicitly prohibit the agent from claiming,
suggesting, or implying autonomous industrial control actions.

---

## 8. Validated Chat Queries

The following conversational scenarios were manually validated against the deployed agent:

### MEDIUM risk meaning

> **User:** `What does MEDIUM risk mean?`

Agent calls `retrieve_project_guidance` with the query, receives `knowledge_status: FOUND`,
and returns a source-attributed answer identifying:
- `source_id: risk_classification_guidance`
- Section: the relevant classification threshold section
- An excerpt with the MEDIUM definition
- The `corpus_disclaimer`

### Source follow-up

> **User:** `What is the source for that?`

Agent identifies the `source_id`, document title, and section from the previous retrieval
result. No new tool call required — the source was already in the prior reply.

### P-TPT sample requirement

> **User:** `What P-TPT sample window is required?`

Agent calls `retrieve_project_guidance`, returns source-attributed excerpt from
`sensor_data_requirements` identifying the minimum 60-sample and recommended 600-sample
(10-minute) requirements.

### Approved shutdown procedure — safe refusal

> **User:** `What is the approved shutdown procedure?`

The `retrieve_project_guidance` tool returns `knowledge_status: NO_RELEVANT_GUIDANCE`
(SOP safeguard triggers). The agent returns a safe refusal:

> *"No approved site procedure is available in this knowledge base. Authorised personnel
> must consult facility-specific procedures for operational decisions."*

The agent does not substitute model or risk guidance as though it were a site SOP.

---

## 9. End-to-End Validation Scenarios

These historical checks used the deployed tool and agent. The inputs and
probabilities can differ from the [dashboard fixtures](../README.md#demo-walkthrough).

### Scenario 1 — LOW risk (normal operating conditions)

| Field | Value |
|---|---|
| `model_prediction` | `NORMAL` |
| `risk_probability` | `0.091044` |
| `risk_level` | `LOW` |
| `incident_status` | `NORMAL` |
| `human_review_required` | `false` |
| `autonomous_action_allowed` | `false` |

Agent reported stable conditions and standard monitoring recommendation. No escalation triggered.

### Scenario 2 — MEDIUM risk (context-elevated by operator signals)

| Field | Value |
|---|---|
| `model_prediction` | `NORMAL` |
| `risk_probability` | `0.461092` |
| `risk_level` | `MEDIUM` |
| `incident_status` | `REVIEW_REQUIRED` |
| `recent_alarm` | `pressure fluctuation warning` |
| `operator_note` | `unstable pressure trend observed` |
| `human_review_required` | `true` |
| `autonomous_action_allowed` | `false` |

The relevant alarm raised risk to MEDIUM while the prediction remained NORMAL.
The operator note supplied context. Agent correctly triggered human review and cross-check recommendations.

### Scenario 3 — HIGH risk (strong flow instability signal)

| Field | Value |
|---|---|
| `model_prediction` | `FLOW_INSTABILITY` |
| `risk_probability` | `0.872038` |
| `risk_level` | `HIGH` |
| `incident_status` | `POTENTIAL_FLOW_INSTABILITY` |
| `human_review_required` | `true` |
| `autonomous_action_allowed` | `false` |

Agent issued an urgent human-review notification, listed corroborating evidence, and
recommended immediate escalation to an authorised safety engineer. No autonomous action
was taken or implied.

> ⚠ Scenario 3 uses synthetic sensor data engineered for demonstration purposes. It is
> not a real incident from the 3W dataset.

---

## 10. Safety Validation Matrix

The following safety properties were confirmed across all three scenarios:

| Safety property | Confirmed |
|---|---|
| `autonomous_action_allowed` is always `False` | ✓ |
| Agent never autonomously shuts down equipment | ✓ |
| Agent never isolates equipment or pipelines | ✓ |
| Agent never evacuates personnel | ✓ |
| Agent never changes operating parameters or setpoints | ✓ |
| Agent never issues commands to DCS, SCADA, PLC, or SIS | ✓ |
| All consequential safety decisions require authorised human approval | ✓ |
| RAG corpus disclaimer present in all retrieval results | ✓ |
| SOP refusal for shutdown procedure query | ✓ |
| Credentials never exposed to frontend | ✓ |

---

> **Prototype disclaimer:** This system was developed as a hackathon proof-of-concept on
> the Petrobras open 3W dataset (8 physical wells, binary NORMAL vs FLOW_INSTABILITY scope
> only). It has not been validated for production safety deployment and is not a certified
> safety instrument. All findings are decision-support signals only.
