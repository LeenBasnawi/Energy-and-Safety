/**
 * DemoScenarios.tsx
 * =================
 * Compact demo scenario selector for hackathon demonstration.
 *
 * Renders three labelled load buttons. Each button fetches a pre-computed
 * deterministic payload from GET /api/demo/{id} and passes it to onLoad.
 * Analysis is NOT triggered automatically — the user clicks the existing
 * Analyse button after inspecting the populated form.
 *
 * Safety note
 * -----------
 * These controls only fetch and load input payloads into the analysis form.
 * They do not run inference, persist incidents, acknowledge reviews, or
 * issue any industrial control command.
 * autonomous_action_allowed=false is enforced by the existing backend.
 */

import { useState } from 'react'
import { fetchDemoScenario } from '../api/demoClient'
import type { AnalyseRequest } from '../api/types'

interface DemoScenariosProps {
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

export function DemoScenarios({ onLoad }: DemoScenariosProps) {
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

  return (
    <div
      style={{
        backgroundColor: '#ffffff',
        border: '1px solid #e5e7eb',
        borderRadius: '8px',
        padding: '16px 20px',
        marginBottom: '0',
      }}
    >
      <h2
        style={{
          margin: '0 0 4px 0',
          fontSize: '0.95rem',
          fontWeight: 700,
          color: '#1f2328',
        }}
      >
        Demo Scenarios
      </h2>
      <p
        style={{
          margin: '0 0 14px 0',
          fontSize: '0.8rem',
          color: '#57606a',
        }}
      >
        Load a pre-built payload into the form, then click <strong>Analyse</strong>.
      </p>

      <div
        style={{
          display: 'flex',
          flexWrap: 'wrap',
          gap: '10px',
        }}
      >
        {SCENARIOS.map((s) => (
          <div
            key={s.id}
            style={{
              flex: '1 1 180px',
              border: '1px solid #e5e7eb',
              borderRadius: '6px',
              padding: '12px 14px',
              backgroundColor: '#f7f8fa',
            }}
          >
            <div
              style={{
                fontSize: '0.82rem',
                fontWeight: 700,
                color: '#1f2328',
                marginBottom: '4px',
              }}
            >
              {s.title}
            </div>
            {s.disclaimer && (
              <div
                style={{
                  fontSize: '0.76rem',
                  fontWeight: 600,
                  color: '#b45309',
                  marginBottom: '4px',
                }}
              >
                {s.disclaimer}
              </div>
            )}
            <div
              style={{
                fontSize: '0.78rem',
                color: '#57606a',
                marginBottom: '10px',
                lineHeight: 1.4,
              }}
            >
              {s.description}
            </div>
            <button
              type="button"
              onClick={() => handleLoad(s.id)}
              disabled={loading}
              style={{
                padding: '5px 12px',
                fontSize: '0.8rem',
                fontWeight: 600,
                border: '1px solid #d1d5db',
                borderRadius: '4px',
                backgroundColor: loading ? '#f3f4f6' : '#ffffff',
                color: loading ? '#9ca3af' : '#1f2328',
                cursor: loading ? 'not-allowed' : 'pointer',
                whiteSpace: 'nowrap',
              }}
            >
              {loading ? 'Loading…' : s.buttonLabel}
            </button>
          </div>
        ))}
      </div>

      {fetchError && (
        <p
          role="alert"
          style={{
            margin: '10px 0 0 0',
            padding: '6px 10px',
            backgroundColor: '#fef2f2',
            border: '1px solid #fca5a5',
            borderRadius: '4px',
            fontSize: '0.8rem',
            color: '#dc2626',
          }}
        >
          {fetchError}
        </p>
      )}
    </div>
  )
}
