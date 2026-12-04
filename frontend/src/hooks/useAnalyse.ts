/**
 * useAnalyse.ts
 * =============
 * Minimal React hook for POST /api/analyse.
 *
 * Exposes:
 *   result  — AnalyseResponse | null
 *   loading — boolean
 *   error   — string | null  (readable message, never a raw object)
 *   submit  — (req: AnalyseRequest) => Promise<void>
 *
 * No external dependencies (no Axios, React Query, Zustand, Redux).
 */

import { useState } from 'react'
import { analyseIncident } from '../api/client'
import type { AnalyseRequest, AnalyseResponse } from '../api/types'

interface UseAnalyseState {
  result: AnalyseResponse | null
  loading: boolean
  error: string | null
  submit: (req: AnalyseRequest) => Promise<void>
  lastSuccessfulSamples: number[] | null
}

export function useAnalyse(): UseAnalyseState {
  const [result, setResult] = useState<AnalyseResponse | null>(null)
  const [loading, setLoading] = useState<boolean>(false)
  const [error, setError] = useState<string | null>(null)
  const [lastSuccessfulSamples, setLastSuccessfulSamples] = useState<number[] | null>(null)

  async function submit(req: AnalyseRequest): Promise<void> {
    setError(null)   // clear previous error before each request
    setLoading(true)

    try {
      const response = await analyseIncident(req)
      setResult(response)
      setLastSuccessfulSamples(req.p_tpt_samples)
    } catch (err) {
      setResult(null)
      setLastSuccessfulSamples(null)
      setError(err instanceof Error ? err.message : 'Request failed')
    } finally {
      setLoading(false)
    }
  }

  return { result, loading, error, submit, lastSuccessfulSamples }
}
