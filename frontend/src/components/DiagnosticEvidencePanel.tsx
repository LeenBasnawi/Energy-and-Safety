import type { DiagnosticEvidence } from '../api/types'

const consistency = {
  consistent: 'Consistent',
  mixed: 'Mixed Sensor Directions',
  insufficient_evidence: 'Insufficient Evidence',
}
const quality = { varying: 'Varying', constant: 'Constant Reading', unavailable: 'Unavailable' }

export function DiagnosticEvidencePanel({ evidence }: { evidence: DiagnosticEvidence }) {
  const sensors = Object.entries(evidence.sensor_diagnostics)
  return (
    <section aria-label="Sensor Diagnostic Evidence" style={{ fontSize: '0.875rem', lineHeight: 1.5 }}>
      <strong>Model 2 &mdash; Sensor Diagnostic Evidence</strong>
      <p>Measurement quality only. This does not change the prediction or review requirements.</p>
      <div>Evidence Level <strong style={{ textTransform: 'capitalize' }}>{evidence.evidence_level}</strong></div>
      <div>Cross-Sensor Consistency <strong>{consistency[evidence.cross_sensor_consistency]}</strong></div>
      {evidence.evidence_reasons.map(reason => <p key={reason}>{reason}</p>)}
      {sensors.length > 0 && (
        <table style={{ width: '100%', textAlign: 'left', fontSize: '0.8rem' }}>
          <thead>
            <tr><th>Sensor</th><th>Sensor Quality</th><th>Historical Deviation</th></tr>
          </thead>
          <tbody>
            {sensors.map(([name, sensor]) => (
              <tr key={name}>
                <th scope="row">{name}</th>
                <td>{quality[sensor.quality_state]}</td>
                <td>{sensor.historical_available ? (sensor.mean_delta_from_history ?? 'Unavailable') : 'Unavailable'}</td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
      {evidence.limitations.length > 0 && (
        <>
          <strong>Limitations</strong>
          <ul style={{ paddingLeft: '1.2rem', marginTop: 4 }}>
            {evidence.limitations.map(item => <li key={item}>{item}</li>)}
          </ul>
        </>
      )}
      {evidence.provenance?.input_id.startsWith('demo:') && (
        <small>{evidence.provenance.input_id} &middot; Illustrative timing only</small>
      )}
    </section>
  )
}
