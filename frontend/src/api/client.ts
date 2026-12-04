/**
 * client.ts
 * =========
 * API client for POST /api/analyse.
 *
 * Uses the Vite dev-server proxy (/api → http://localhost:8001) so the
 * backend URL is never hardcoded in source. No third-party HTTP library.
 *
 * Error handling
 * --------------
 * FastAPI may return two distinct error shapes:
 *
 *   HTTP 400: { "detail": "string message" }
 *   HTTP 422: { "detail": [{ "msg": "...", "loc": [...] }, ...] }
 *
 * extractDetail() converts either shape to a readable string before it
 * reaches new Error(). A raw array is never passed to Error().
 */

import type { AnalyseRequest, AnalyseResponse, ChatRequest, ChatResponse, IncidentListResponse, IncidentRecord } from './types'

/** Convert a FastAPI error body into a human-readable string. */
function extractDetail(body: unknown): string {
  if (typeof body !== 'object' || body === null) return 'Request failed'
  const b = body as Record<string, unknown>

  // HTTP 400: { "detail": "string message" }
  if (typeof b.detail === 'string') return b.detail

  // HTTP 422: { "detail": [{ "msg": "...", "loc": [...] }, ...] }
  if (Array.isArray(b.detail)) {
    const lines = b.detail
      .map((item) => {
        if (typeof item !== 'object' || item === null) return String(item)
        const e = item as Record<string, unknown>
        const loc = Array.isArray(e.loc)
          ? (e.loc as unknown[]).map(String).join(' → ')
          : ''
        const msg = typeof e.msg === 'string' ? e.msg : ''
        return loc ? `${loc}: ${msg}` : msg
      })
      .filter(Boolean)
    return lines.length > 0 ? lines.join('; ') : 'Validation error'
  }

  return 'Request failed'
}

/**
 * Send a P-TPT sensor window to the incident-analysis API.
 *
 * @throws Error with a readable message on HTTP 4xx/5xx or network failure.
 */
export async function analyseIncident(
  req: AnalyseRequest,
): Promise<AnalyseResponse> {
  let res: Response

  try {
    res = await fetch('/api/analyse', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(req),
    })
  } catch {
    throw new Error('Request failed — could not reach the API server')
  }

  if (!res.ok) {
    const body = await res.json().catch(() => null)
    throw new Error(extractDetail(body))
  }

  return res.json() as Promise<AnalyseResponse>
}

/**
 * Retrieve the persisted incident history from GET /api/incidents.
 *
 * @throws Error with a readable message on HTTP 4xx/5xx or network failure.
 */
export async function fetchIncidents(): Promise<IncidentListResponse> {
  let res: Response

  try {
    res = await fetch('/api/incidents')
  } catch {
    throw new Error('Request failed — could not reach the API server')
  }

  if (!res.ok) {
    const body = await res.json().catch(() => null)
    throw new Error(extractDetail(body))
  }

  return res.json() as Promise<IncidentListResponse>
}

/**
 * Record that an authorised human has reviewed an incident assessment.
 * Audit metadata only — does not authorise operational actions.
 *
 * @throws Error with a readable message on HTTP 4xx/5xx or network failure.
 */
export async function acknowledgeReview(
  incidentId: string,
  reviewedBy: string,
): Promise<IncidentRecord> {
  let res: Response

  try {
    res = await fetch(`/api/incidents/${incidentId}/acknowledge-review`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ reviewed_by: reviewedBy }),
    })
  } catch {
    throw new Error('Request failed — could not reach the API server')
  }

  if (!res.ok) {
    const body = await res.json().catch(() => null)
    throw new Error(extractDetail(body))
  }

  return res.json() as Promise<IncidentRecord>
}

/**
 * Send a chat message to the incident-analysis agent via POST /api/chat.
 * Supports conversation continuity via thread_id.
 *
 * @throws Error with a readable message on HTTP 4xx/5xx or network failure.
 */
export async function sendChatMessage(
  req: ChatRequest,
): Promise<ChatResponse> {
  let res: Response

  try {
    res = await fetch('/api/chat', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(req),
    })
  } catch {
    throw new Error('Request failed — could not reach the API server')
  }

  if (!res.ok) {
    const body = await res.json().catch(() => null)
    throw new Error(extractDetail(body))
  }

  return res.json() as Promise<ChatResponse>
}
