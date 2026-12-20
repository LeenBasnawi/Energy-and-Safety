import { Icon } from './Icon'
import { useState } from 'react'
import { fetchDemoScenario } from '../api/demoClient'
import type { AnalyseRequest } from '../api/types'

interface DemoScenariosProps {
  selected?: string
  onLoad: (payload: AnalyseRequest) => void
}

interface Scenario {
  id: string
  buttonLabel: string
  title: string
  description: string
  disclaimer?: string
}

const SCENARIOS: Scenario[] = [
  {
    id: 'normal',
    buttonLabel: 'Load Normal',
    title: 'Normal — Stable Operation',
    description: '600-sample stable signal. Expected: LOW risk, no human review required.',
  },
  {
    id: 'review_required',
    buttonLabel: 'Load Review Required',
    title: 'Review Required — Pressure Anomaly',
    description: '600-sample pressure fluctuation. Expected: MEDIUM risk and human review.',
  },
  {
    id: 'high_risk_stress_test',
    buttonLabel: 'Load High-Risk Stress Test',
    title: 'Synthetic High-Risk Stress Test',
    description: 'Expected: HIGH risk and human review.',
    disclaimer: 'Synthetic stress-test data for demonstration only.',
  },
]

export function DemoScenarios({ onLoad, selected }: DemoScenariosProps) {
  const [loading, setLoading] = useState(false)
  const [fetchError, setFetchError] = useState<string | null>(null)

  function handleLoad(scenarioId: string) {
    setLoading(true)
    setFetchError(null)
    fetchDemoScenario(scenarioId)
      .then((payload) => {
        onLoad(payload)
      })
      .catch((err: unknown) => {
        setFetchError(err instanceof Error ? err.message : 'Failed to load scenario')
      })
      .finally(() => {
        setLoading(false)
      })
  }

  return <div className="demos">
    <div className="label">Demo scenarios</div>
    <div className="choices">
      {SCENARIOS.map((item, i) =>
        <button key={item.id} type="button" title={item.description} disabled={loading}
          aria-label={item.buttonLabel} aria-pressed={selected === item.id} onClick={() => handleLoad(item.id)}>
          <Icon name={(['check', 'review', 'alert'] as const)[i]} size={17} />
          {item.buttonLabel.slice(5)}
        </button>)}
    </div>
    <small>High-Risk Stress Test · {SCENARIOS[2].disclaimer}</small>
    {loading && <p role="status">Loading scenario…</p>}
    {fetchError && <p role="alert">{fetchError}</p>}
  </div>
}
