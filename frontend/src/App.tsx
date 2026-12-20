import { AgentChat } from './components/AgentChat'
import { AnalysisForm } from './components/AnalysisForm'
import { IncidentTable } from './components/IncidentTable'
import { ResultPanel } from './components/ResultPanel'
import { SensorChart } from './components/SensorChart'
import { Sidebar } from './components/Sidebar'
import { Icon } from './components/Icon'
import { RiskBadge } from './components/RiskBadge'
import type { AnalyseResponse } from './api/types'
import { useAnalyse } from './hooks/useAnalyse'
import { useIncidents } from './hooks/useIncidents'

function Summary({ result }: { result: AnalyseResponse | null }) {
  const cards = [
    ['gauge', 'Risk Level', result && <RiskBadge riskLevel={result.risk_level} />],
    ['incidents', 'Incident Status', result?.incident_status.replaceAll('_', ' ')],
    ['review', 'Human Review', result && (result.human_review_required ? 'Required' : 'Not Required')],
    ['cube', 'Model', result?.model_version],
  ] as const
  return <section aria-label="Analysis summary" className="metrics" aria-live="polite">
    {cards.map(([icon, label, value]) => <div key={label} className="card metric">
      <span className="tile"><Icon name={icon} size={23} /></span>
      <div><div className="label">{label}</div><strong>{value ?? 'No Result'}</strong></div>
    </div>)}
  </section>
}

export default function App() {
  const { result, loading, error, submit, lastSuccessfulSamples } = useAnalyse()
  const history = useIncidents()
  return <>
    <Sidebar />
    <main id="overview">
      <header className="top">
        <div><h1>Energy &amp; Safety — Incident Analysis</h1>
          <p>AI-powered predictive assessment, sensor diagnostics, and human decision support for energy operations.</p>
        </div>
        <span className="badge"><Icon name="shield" size={17} />Decision Support</span>
      </header>
      <Summary result={result} />
      <div className="workspace">
        <div className="stack">
          <SensorChart samples={lastSuccessfulSamples ?? []} />
          <AnalysisForm loading={loading} error={error} onSubmit={submit} />
          <ResultPanel result={result} />
        </div>
        <AgentChat />
      </div>
      <IncidentTable incidents={history.incidents} total={history.total} loading={history.loading}
        error={history.error} onRefresh={history.reload} onRowUpdate={history.updateRow} />
    </main>
  </>
}
