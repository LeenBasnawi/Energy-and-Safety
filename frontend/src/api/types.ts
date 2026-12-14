/**
 * types.ts
 * ========
 * TypeScript mirrors of the FastAPI request/response models.
 *
 * These interfaces must stay in sync with:
 *   api/models/request.py  — AnalyseRequest
 *   api/models/response.py — AnalyseResponse
 *   api/models/incident.py — IncidentRecord, IncidentListResponse
 *   api/models/chat.py     — ChatRequest, ChatResponse
 *
 * Do not add frontend-only fields here.
 */

export interface AnalyseRequest {
  diagnostic_scenario_id?: string
  p_tpt_samples: number[]
  well_id?: string | null
  recent_alarm?: string | null
  maintenance_context?: string | null
  operator_note?: string | null
}

export type EvidenceLevel = 'sufficient' | 'limited' | 'insufficient' | 'unavailable'
export type QualityState = 'varying' | 'constant' | 'unavailable'

export interface HistoricalComparison {
  historical_available: boolean
  historical_median: number | null
  mean_delta_from_history: number | null
}

export interface SensorDiagnostic extends HistoricalComparison {
  available: boolean
  valid_ratio: number
  quality_state: QualityState
  current_summary: Record<
    'mean' | 'std' | 'range' | 'iqr' | 'slope' | 'first_diff_mean' | 'first_diff_std',
    number | null
  >
}

interface Interval {
  start: string
  end_exclusive: string
}

export interface DiagnosticProvenance {
  input_id: string
  window: Interval
  history: Interval | null
  sensors_evaluated: string[]
}

export interface DiagnosticEvidence {
  model2_type: 'diagnostic_evidence'
  predictive_classification: false
  autonomous_action_allowed: false
  evidence_level: EvidenceLevel
  evidence_reasons: string[]
  cross_sensor_consistency: 'consistent' | 'mixed' | 'insufficient_evidence'
  compared_directions: Record<string, 'up' | 'down'>
  sensor_diagnostics: Record<string, SensorDiagnostic>
  limitations: string[]
  provenance: DiagnosticProvenance | null
}

export interface AnalyseResponse {
  diagnostic_evidence?: DiagnosticEvidence | null
  model_prediction: string
  risk_probability: number
  risk_level: 'LOW' | 'MEDIUM' | 'HIGH'
  incident_status: 'NORMAL' | 'REVIEW_REQUIRED' | 'POTENTIAL_FLOW_INSTABILITY'
  summary: string
  evidence: string[]
  recommended_actions: string[]
  human_review_required: boolean
  /** Always false — this system never issues autonomous safety commands. */
  autonomous_action_allowed: false
  model_version: string
}

/** Mirror of api/models/incident.py IncidentRecord */
export interface IncidentRecord {
  incident_id: string
  timestamp: string             // ISO-8601 string from the backend
  well_id: string | null
  risk_level: 'LOW' | 'MEDIUM' | 'HIGH'
  model_prediction: string
  risk_probability: number
  human_review_required: boolean
  // Review acknowledgement — audit metadata only. Not operational authorisation.
  review_acknowledged: boolean
  reviewed_by: string | null
  reviewed_at: string | null
}

/** Mirror of api/models/incident.py IncidentListResponse */
export interface IncidentListResponse {
  incidents: IncidentRecord[]
  total: number
}

/** Mirror of POST /api/chat request body */
export interface ChatRequest {
  message: string
  thread_id?: string | null
}

/** Mirror of POST /api/chat response body */
export interface ChatResponse {
  message: string
  thread_id?: string | null
}
