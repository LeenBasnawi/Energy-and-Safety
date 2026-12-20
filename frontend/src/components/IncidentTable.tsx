import { Icon } from './Icon'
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

  if (!inc.human_review_required) return <span>Not Required</span>
  if (inc.review_acknowledged) return <div>
    <strong>Reviewed</strong> {inc.reviewed_by}
    {inc.reviewed_at && <div>{formatTimestamp(inc.reviewed_at)}</div>}
  </div>
  if (!formOpen) return <button className="quiet" onClick={() => {
    setFormOpen(true)
    setApiError(null)
    setNameError(null)
  }}>Acknowledge Review</button>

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

  return <div className="review-form">
    <p>Acknowledgement records human review only. It does not authorize operational action.</p>
    <label>Reviewer name<input value={name} disabled={submitting} onChange={e => {
      setName(e.target.value)
      setNameError(null)
    }} /></label>
    {(nameError || apiError) && <p role="alert">{nameError || apiError}</p>}
    <button className="primary" onClick={handleSubmit} disabled={submitting}>{submitting ? 'Submitting…' : 'Submit'}</button>
    <button onClick={() => { setFormOpen(false); setName(''); setNameError(null); setApiError(null) }} disabled={submitting}>Cancel</button>
  </div>
}

export function IncidentTable({ incidents, total, loading, error, onRefresh, onRowUpdate }: IncidentTableProps) {
  return <section className="card history" id="incidents">
    <div className="bar pad">
      <h2><Icon name="clock" />Recent Incidents <span className="count">{total}</span></h2>
      <button onClick={onRefresh} disabled={loading}><Icon name="refresh" size={16} />{loading ? 'Loading…' : 'Refresh'}</button>
    </div>
    {error && <p role="alert">{error}</p>}
    {!loading && !error && !incidents.length && <div className="empty-history">
      <Icon name="incidents" size={26} />No incidents recorded yet.
    </div>}
    {incidents.length > 0 && <div className="scroll" tabIndex={0} aria-label="Incident history">
      <table>
        <thead><tr>{['Incident ID','Date / Time','Well ID','Risk Level','Prediction','Probability','Review Required','Review','Export']
          .map(title => <th key={title}>{title}</th>)}</tr></thead>
        <tbody>{incidents.map(inc => <tr key={inc.incident_id}>
          <td title={inc.incident_id}>{inc.incident_id.slice(0, 8)}</td>
          <td>{formatTimestamp(inc.timestamp)}</td><td>{inc.well_id ?? '—'}</td>
          <td><RiskBadge riskLevel={inc.risk_level} /></td><td>{inc.model_prediction}</td>
          <td>{inc.risk_probability.toFixed(4)}</td><td>{inc.human_review_required ? 'Yes' : 'No'}</td>
          <td><ReviewCell inc={inc} onUpdated={onRowUpdate} /></td>
          <td>{['json','md'].map(format => <a key={format}
            href={'/api/incidents/' + inc.incident_id + '/export?format=' + format}
            download={'incident_' + inc.incident_id + '.' + format}
            aria-label={'Export incident ' + inc.incident_id + ' as ' + format}>{format.toUpperCase()}</a>)}</td>
        </tr>)}</tbody>
      </table>
    </div>}
  </section>
}
