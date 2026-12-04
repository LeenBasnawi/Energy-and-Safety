/**
 * IncidentTable.tsx
 * =================
 * Read-only table of persisted incidents from GET /api/incidents.
 *
 * Columns: Timestamp | Well ID | Risk | Prediction | Probability | Human Review | Export | Review
 *
 * - Reuses RiskBadge for the Risk column.
 * - Probability is displayed to 4 decimal places.
 * - Missing well_id renders as an em-dash (—).
 * - human_review_required renders as "Yes" or "No".
 * - Export column: JSON and MD download links.
 * - Review column:
 *     human_review_required=false → em-dash
 *     unacknowledged              → "Acknowledge Review" button with inline form
 *     acknowledged                → read-only audit display
 *
 * Safety note
 * -----------
 * Acknowledgement records human review only. It does not authorise
 * operational actions or OT/ICS commands.
 */

import { useState } from 'react'
import { acknowledgeReview } from '../api/client'
import type { IncidentRecord } from '../api/types'
import { RiskBadge } from './RiskBadge'

interface IncidentTableProps {
  incidents: IncidentRecord[]
  total: number
  loading: boolean
  error: string | null
  onRefresh: () => void
  onRowUpdate: (updated: IncidentRecord) => void
}

/** Format an ISO-8601 timestamp to a readable local string. */
function formatTimestamp(iso: string): string {
  try {
    return new Date(iso).toLocaleString()
  } catch {
    return iso
  }
}

const TH_STYLE: React.CSSProperties = {
  padding: '8px 12px',
  textAlign: 'left',
  fontSize: '0.8rem',
  fontWeight: 700,
  color: '#57606a',
  textTransform: 'uppercase',
  letterSpacing: '0.04em',
  borderBottom: '2px solid #e5e7eb',
  whiteSpace: 'nowrap',
}

const TD_STYLE: React.CSSProperties = {
  padding: '8px 12px',
  fontSize: '0.875rem',
  color: '#1f2328',
  borderBottom: '1px solid #e5e7eb',
  verticalAlign: 'top',
}

// ---------------------------------------------------------------------------
// ReviewCell — isolated per-row state
// ---------------------------------------------------------------------------

interface ReviewCellProps {
  inc: IncidentRecord
  onUpdated: (updated: IncidentRecord) => void
}

function ReviewCell({ inc, onUpdated }: ReviewCellProps) {
  const [formOpen, setFormOpen] = useState(false)
  const [name, setName] = useState('')
  const [nameError, setNameError] = useState<string | null>(null)
  const [submitting, setSubmitting] = useState(false)
  const [apiError, setApiError] = useState<string | null>(null)

  // Case A — review not required
  if (!inc.human_review_required) {
    return <span style={{ color: '#9ca3af' }}>{'—'}</span>
  }

  // Case C — already reviewed
  if (inc.review_acknowledged) {
    return (
      <div style={{ lineHeight: 1.5 }}>
        <span style={{ fontWeight: 700, color: '#16a34a', fontSize: '0.85rem' }}>
          Reviewed
        </span>
        {inc.reviewed_by && (
          <div style={{ fontSize: '0.8rem', color: '#57606a' }}>{inc.reviewed_by}</div>
        )}
        {inc.reviewed_at && (
          <div style={{ fontSize: '0.78rem', color: '#9ca3af' }}>
            {formatTimestamp(inc.reviewed_at)}
          </div>
        )}
      </div>
    )
  }

  // Case B — review required, not yet acknowledged
  if (!formOpen) {
    return (
      <button
        type="button"
        onClick={() => {
          setFormOpen(true)
          setName('')
          setNameError(null)
          setApiError(null)
        }}
        style={{
          padding: '4px 10px',
          fontSize: '0.8rem',
          fontWeight: 600,
          border: '1px solid #d1d5db',
          borderRadius: '5px',
          backgroundColor: '#ffffff',
          color: '#1f2328',
          cursor: 'pointer',
          whiteSpace: 'nowrap',
        }}
      >
        Acknowledge Review
      </button>
    )
  }

  // Inline form
  function handleSubmit() {
    const trimmed = name.trim()
    if (!trimmed) {
      setNameError('Reviewer name is required.')
      return
    }
    setNameError(null)
    setApiError(null)
    setSubmitting(true)
    acknowledgeReview(inc.incident_id, trimmed)
      .then((updated) => {
        onUpdated(updated)
        setFormOpen(false)
      })
      .catch((err: unknown) => {
        setApiError(err instanceof Error ? err.message : 'Request failed')
      })
      .finally(() => {
        setSubmitting(false)
      })
  }

  return (
    <div style={{ minWidth: '200px' }}>
      {/* Safety helper text */}
      <p
        style={{
          margin: '0 0 6px 0',
          fontSize: '0.74rem',
          color: '#57606a',
          fontStyle: 'italic',
        }}
      >
        Acknowledgement records human review only. It does not authorize
        operational action.
      </p>

      {/* Reviewer name input */}
      <label
        style={{ display: 'block', fontSize: '0.78rem', fontWeight: 600, marginBottom: '3px' }}
      >
        Reviewer name
      </label>
      <input
        type="text"
        value={name}
        onChange={(e) => {
          setName(e.target.value)
          if (nameError) setNameError(null)
        }}
        placeholder="Enter name"
        disabled={submitting}
        style={{
          width: '100%',
          padding: '4px 8px',
          fontSize: '0.85rem',
          border: `1px solid ${nameError ? '#f87171' : '#d1d5db'}`,
          borderRadius: '4px',
          boxSizing: 'border-box',
          marginBottom: '4px',
        }}
      />
      {nameError && (
        <p style={{ margin: '0 0 4px 0', fontSize: '0.78rem', color: '#dc2626' }}>
          {nameError}
        </p>
      )}
      {apiError && (
        <p style={{ margin: '0 0 4px 0', fontSize: '0.78rem', color: '#dc2626' }}>
          {apiError}
        </p>
      )}

      {/* Action buttons */}
      <div style={{ display: 'flex', gap: '6px', marginTop: '4px' }}>
        <button
          type="button"
          onClick={handleSubmit}
          disabled={submitting}
          style={{
            padding: '3px 10px',
            fontSize: '0.8rem',
            fontWeight: 600,
            border: '1px solid #3b82d4',
            borderRadius: '4px',
            backgroundColor: submitting ? '#eff6ff' : '#3b82d4',
            color: submitting ? '#93c5fd' : '#ffffff',
            cursor: submitting ? 'not-allowed' : 'pointer',
          }}
        >
          {submitting ? 'Submitting…' : 'Submit'}
        </button>
        <button
          type="button"
          onClick={() => {
            setFormOpen(false)
            setName('')
            setNameError(null)
            setApiError(null)
          }}
          disabled={submitting}
          style={{
            padding: '3px 10px',
            fontSize: '0.8rem',
            fontWeight: 600,
            border: '1px solid #d1d5db',
            borderRadius: '4px',
            backgroundColor: '#ffffff',
            color: '#57606a',
            cursor: submitting ? 'not-allowed' : 'pointer',
          }}
        >
          Cancel
        </button>
      </div>
    </div>
  )
}

// ---------------------------------------------------------------------------
// IncidentTable
// ---------------------------------------------------------------------------

export function IncidentTable({
  incidents,
  total,
  loading,
  error,
  onRefresh,
  onRowUpdate,
}: IncidentTableProps) {
  return (
    <section
      aria-label="Incident History"
      style={{
        flex: '1 1 100%',
        backgroundColor: '#ffffff',
        border: '1px solid #e5e7eb',
        borderRadius: '8px',
        padding: '20px',
      }}
    >
      {/* ── Section header ── */}
      <div
        style={{
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'space-between',
          marginBottom: '16px',
          gap: '12px',
          flexWrap: 'wrap',
        }}
      >
        <h2
          style={{
            margin: 0,
            fontSize: '0.95rem',
            fontWeight: 700,
            color: '#1f2328',
          }}
        >
          Incident History ({total})
        </h2>

        <button
          type="button"
          onClick={onRefresh}
          disabled={loading}
          style={{
            padding: '5px 14px',
            fontSize: '0.85rem',
            fontWeight: 600,
            border: '1px solid #d1d5db',
            borderRadius: '6px',
            backgroundColor: loading ? '#f3f4f6' : '#ffffff',
            color: loading ? '#9ca3af' : '#1f2328',
            cursor: loading ? 'not-allowed' : 'pointer',
          }}
        >
          {loading ? 'Loading…' : 'Refresh'}
        </button>
      </div>

      {/* ── Error state ── */}
      {error !== null && (
        <p
          role="alert"
          style={{
            margin: '0 0 12px 0',
            padding: '8px 12px',
            backgroundColor: '#fef2f2',
            border: '1px solid #fca5a5',
            borderRadius: '6px',
            fontSize: '0.875rem',
            color: '#dc2626',
          }}
        >
          {error}
        </p>
      )}

      {/* ── Empty state ── */}
      {!loading && error === null && incidents.length === 0 && (
        <p style={{ margin: 0, fontSize: '0.875rem', color: '#57606a' }}>
          No incidents recorded yet.
        </p>
      )}

      {/* ── Table ── */}
      {incidents.length > 0 && (
        <div style={{ overflowX: 'auto' }}>
          <table
            style={{
              width: '100%',
              borderCollapse: 'collapse',
              tableLayout: 'auto',
            }}
          >
            <thead>
              <tr>
                <th style={TH_STYLE}>Timestamp</th>
                <th style={TH_STYLE}>Well ID</th>
                <th style={TH_STYLE}>Risk</th>
                <th style={TH_STYLE}>Prediction</th>
                <th style={{ ...TH_STYLE, textAlign: 'right' }}>Probability</th>
                <th style={TH_STYLE}>Human Review</th>
                <th style={TH_STYLE}>Export</th>
                <th style={TH_STYLE}>Review</th>
              </tr>
            </thead>
            <tbody>
              {incidents.map((inc) => (
                <tr key={inc.incident_id}>
                  <td style={TD_STYLE}>{formatTimestamp(inc.timestamp)}</td>
                  <td style={{ ...TD_STYLE, color: inc.well_id ? '#1f2328' : '#9ca3af' }}>
                    {inc.well_id ?? '—'}
                  </td>
                  <td style={TD_STYLE}>
                    <RiskBadge riskLevel={inc.risk_level} />
                  </td>
                  <td style={TD_STYLE}>{inc.model_prediction}</td>
                  <td style={{ ...TD_STYLE, textAlign: 'right', fontVariantNumeric: 'tabular-nums' }}>
                    {inc.risk_probability.toFixed(4)}
                  </td>
                  <td style={TD_STYLE}>{inc.human_review_required ? 'Yes' : 'No'}</td>
                  <td style={{ ...TD_STYLE, whiteSpace: 'nowrap' }}>
                    <a
                      href={`/api/incidents/${inc.incident_id}/export?format=json`}
                      download={`incident_${inc.incident_id}.json`}
                      aria-label={`Export incident ${inc.incident_id} as JSON`}
                      style={{
                        fontSize: '0.8rem',
                        fontWeight: 600,
                        color: '#3b82d4',
                        textDecoration: 'none',
                        marginRight: '8px',
                      }}
                    >
                      JSON
                    </a>
                    <a
                      href={`/api/incidents/${inc.incident_id}/export?format=md`}
                      download={`incident_${inc.incident_id}.md`}
                      aria-label={`Export incident ${inc.incident_id} as Markdown`}
                      style={{
                        fontSize: '0.8rem',
                        fontWeight: 600,
                        color: '#3b82d4',
                        textDecoration: 'none',
                      }}
                    >
                      MD
                    </a>
                  </td>
                  <td style={TD_STYLE}>
                    <ReviewCell inc={inc} onUpdated={onRowUpdate} />
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </section>
  )
}
