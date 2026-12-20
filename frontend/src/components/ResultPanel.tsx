import { Icon } from './Icon'
import { DiagnosticEvidencePanel } from './DiagnosticEvidencePanel'
import type { AnalyseResponse } from '../api/types'
import { HumanReviewBanner } from './HumanReviewBanner'
import { RiskBadge } from './RiskBadge'

function formatProbability(p: number): string {
  return `${(p * 100).toFixed(1)}%`
}

/** Strip Markdown bold markers (**) from a summary string for plain-text display. */
function stripBold(text: string): string {
  return text.replaceAll('**', '')
}


export function ResultPanel({ result }: { result: AnalyseResponse | null }) {
  return <section className="stack" id="models" aria-label="Analysis result" aria-live="polite">
    <article className="card pad assessment">
      <div className="bar">
        <h2><Icon name="cube" />Model 1 — Predictive Assessment</h2>
        {result?.diagnostic_evidence && <a className="jump" href="#diagnostics">Model 2 · Sensor evidence ↓</a>}
      </div>
      {result ? <>
        <HumanReviewBanner required={result.human_review_required} riskLevel={result.risk_level} />
        <dl className="readings">
          <div><dt>Prediction</dt><dd>{result.model_prediction}</dd></div>
          <div><dt>Risk probability</dt><dd>{formatProbability(result.risk_probability)}</dd></div>
          <div><dt>Risk level</dt><dd><RiskBadge riskLevel={result.risk_level} /></dd></div>
          <div><dt>Incident status</dt><dd>{result.incident_status}</dd></div>
          <div><dt>Human review</dt><dd>{result.human_review_required ? 'Required' : 'Not Required'}</dd></div>
        </dl>
        <p>{stripBold(result.summary)}</p>
        <h3>Supporting evidence</h3>
        <ul>{result.evidence.map((line, index) => <li key={index}>{line}</li>)}</ul>
        {!result.evidence.length && <p>No supporting evidence returned.</p>}
        <h3>Recommended actions</h3>
        <ol>{result.recommended_actions.map((line, index) => <li key={index}>{line}</li>)}</ol>
        {!result.recommended_actions.length && <p>No recommended actions returned.</p>}
      </> : <p>Run an analysis to see the prediction and review requirements.</p>}
      <div className="notice"><Icon name="shield" /><div>Decision-support only. No autonomous operational actions are executed.
        All consequential decisions require authorised human approval.
        <code>autonomous_action_allowed = {result?.autonomous_action_allowed ? 'True' : 'False'}</code>
      </div></div>
    </article>
    {result?.diagnostic_evidence && <DiagnosticEvidencePanel evidence={result.diagnostic_evidence} />}
  </section>
}
