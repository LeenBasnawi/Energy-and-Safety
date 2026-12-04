/**
 * demoClient.ts
 * =============
 * Fetch a pre-computed demo scenario payload from GET /api/demo/{scenarioId}.
 *
 * Returns the AnalyseRequest payload only — does not run analysis and does not
 * submit to POST /api/analyse.  The caller is responsible for populating the
 * form and letting the user trigger analysis manually.
 *
 * Uses the Vite dev-server proxy (/api → http://localhost:8000) so the
 * backend URL is never hardcoded.
 */

import type { AnalyseRequest } from './types'

/**
 * Retrieve a deterministic demo scenario payload by ID.
 *
 * Supported IDs: "normal", "review_required", "high_risk_stress_test"
 *
 * @throws Error with a readable message on HTTP 4xx/5xx or network failure.
 */
export async function fetchDemoScenario(scenarioId: string): Promise<AnalyseRequest> {
  let res: Response

  try {
    res = await fetch(`/api/demo/${scenarioId}`)
  } catch {
    throw new Error('Request failed — could not reach the API server')
  }

  if (!res.ok) {
    let detail = 'Demo scenario not found.'
    try {
      const body = await res.json()
      if (typeof body?.detail === 'string') detail = body.detail
    } catch {
      // ignore parse failure — use default message
    }
    throw new Error(detail)
  }

  return res.json() as Promise<AnalyseRequest>
}
