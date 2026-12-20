import { Icon } from './Icon'
import type { DiagnosticEvidence } from '../api/types'

const consistency = {
  consistent: 'Consistent',
  mixed: 'Mixed Sensor Directions',
  insufficient_evidence: 'Insufficient Evidence',
}
const quality = { varying: 'Varying', constant: 'Constant', unavailable: 'Unavailable' }

export function DiagnosticEvidencePanel({ evidence }: { evidence: DiagnosticEvidence }) {
  const sensors = Object.entries(evidence.sensor_diagnostics)
  return <section id="diagnostics" className="card pad diagnostics" aria-label="Sensor Diagnostic Evidence">
    <div className="bar">
      <h2><Icon name="sensor" />Model 2 — Sensor Diagnostic Evidence</h2>
      <span className="badge">Non-Predictive Evidence</span>
    </div>
    <p>Measurement quality only. This does not change the prediction or review requirements.</p>
    <dl className="readings">
      <div><dt>Evidence Level</dt><dd className="capitalize">{evidence.evidence_level}</dd></div>
      <div><dt>Cross-Sensor Consistency</dt><dd>{consistency[evidence.cross_sensor_consistency]}</dd></div>
    </dl>
    {evidence.evidence_reasons.map(reason => <p key={reason}>{reason}</p>)}
    {sensors.length > 0 && <div className="scroll">
      <table>
        <thead><tr><th>Sensor</th><th>Sensor Quality</th><th>Historical Deviation</th></tr></thead>
        <tbody>{sensors.map(([name, sensor]) => <tr key={name}>
          <th scope="row">{name}</th>
          <td><span className={'state ' + sensor.quality_state}>{quality[sensor.quality_state]}</span></td>
          <td>{sensor.historical_available ? (sensor.mean_delta_from_history ?? 'Unavailable') : 'Unavailable'}</td>
        </tr>)}</tbody>
      </table>
    </div>}
    {evidence.limitations.length > 0 && <>
      <h3>Limitations</h3>
      <ul>{evidence.limitations.map(line => <li key={line}>{line}</li>)}</ul>
    </>}
    {evidence.provenance && <small>Source · {evidence.provenance.input_id}
      {evidence.provenance.input_id.startsWith('demo:') && ' · Illustrative timing only'}
    </small>}
  </section>
}
