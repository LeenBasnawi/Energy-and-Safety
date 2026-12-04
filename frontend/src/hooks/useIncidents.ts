/**
 * useIncidents.ts
 * ===============
 * React hook for fetching the persisted incident history.
 *
 * - Fetches once on mount.
 * - Exposes a `reload` callback for manual refresh (e.g. a Refresh button).
 * - No polling; no auto-refresh after analysis.
 */

import { useCallback, useEffect, useState } from 'react'
import { fetchIncidents } from '../api/client'
import type { IncidentRecord } from '../api/types'

interface UseIncidentsResult {
  incidents: IncidentRecord[]
  total: number
  loading: boolean
  error: string | null
  reload: () => void
  /** Replace a single row in the local list without a full reload. */
  updateRow: (updated: IncidentRecord) => void
}

export function useIncidents(): UseIncidentsResult {
  const [incidents, setIncidents] = useState<IncidentRecord[]>([])
  const [total, setTotal] = useState(0)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)

  const load = useCallback(() => {
    setLoading(true)
    setError(null)
    fetchIncidents()
      .then((data) => {
        setIncidents(data.incidents)
        setTotal(data.total)
      })
      .catch((err: unknown) => {
        setError(err instanceof Error ? err.message : 'Failed to load incidents')
      })
      .finally(() => {
        setLoading(false)
      })
  }, [])

  const updateRow = useCallback((updated: IncidentRecord) => {
    setIncidents((prev) =>
      prev.map((inc) => (inc.incident_id === updated.incident_id ? updated : inc)),
    )
  }, [])

  useEffect(() => {
    load()
  }, [load])

  return { incidents, total, loading, error, reload: load, updateRow }
}
