/**
 * App.tsx
 * =======
 * Industrial operations dashboard shell — Step 2 visual redesign.
 *
 * Layout: deep-navy header, full-width content shell, dashboard card sections.
 * Styling: CSS custom properties from index.css; inline styles for layout.
 *
 * Safety note
 * -----------
 * This dashboard is a decision-support prototype.
 * No autonomous industrial control actions are present.
 */

import { useState } from 'react'
import { AgentChat } from './components/AgentChat'
import { AnalysisForm } from './components/AnalysisForm'
import { DemoScenarios } from './components/DemoScenarios'
import { IncidentTable } from './components/IncidentTable'
import { ResultPanel } from './components/ResultPanel'
import { SensorChart } from './components/SensorChart'
import type { AnalyseRequest } from './api/types'
import { useAnalyse } from './hooks/useAnalyse'
import { useIncidents } from './hooks/useIncidents'

// ---------------------------------------------------------------------------
// Shared card style — applied to all major section wrappers
// ---------------------------------------------------------------------------

const cardStyle: React.CSSProperties = {
  backgroundColor: '#ffffff',
  border: '1px solid #e2e8f0',
  borderRadius: '14px',
  padding: '24px',
  boxShadow: '0 1px 3px rgba(15,23,42,0.07), 0 1px 2px rgba(15,23,42,0.05)',
}

// ---------------------------------------------------------------------------
// App
// ---------------------------------------------------------------------------

function App() {
  const { result, loading, error, submit, lastSuccessfulSamples } = useAnalyse()
  const [loadedScenario, setLoadedScenario] = useState<AnalyseRequest | null>(null)
  const {
    incidents,
    total,
    loading: incLoading,
    error: incError,
    reload: reloadIncidents,
    updateRow,
  } = useIncidents()

  return (
    <div
      style={{
        minHeight: '100vh',
        backgroundColor: '#f0f4f8',
        fontFamily: "'Inter', system-ui, 'Segoe UI', Roboto, sans-serif",
        color: '#0f172a',
        display: 'flex',
        flexDirection: 'column',
      }}
    >

      {/* ── Top header — deep navy ── */}
      <header
        style={{
          backgroundColor: '#0d1526',
          borderBottom: '1px solid rgba(255,255,255,0.07)',
          padding: '0 32px',
          display: 'flex',
          alignItems: 'center',
          height: '56px',
          flexShrink: 0,
        }}
      >
        {/* Brand mark */}
        <div
          style={{
            display: 'flex',
            alignItems: 'center',
            gap: '12px',
          }}
        >
          {/* Logo mark — geometric diamond in teal */}
          <div
            aria-hidden="true"
            style={{
              width: '28px',
              height: '28px',
              borderRadius: '6px',
              background: 'linear-gradient(135deg, #14b8a6 0%, #0d9488 100%)',
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'center',
              flexShrink: 0,
            }}
          >
            <div
              style={{
                width: '12px',
                height: '12px',
                border: '2px solid rgba(255,255,255,0.9)',
                borderRadius: '2px',
                transform: 'rotate(45deg)',
              }}
            />
          </div>

          {/* Title group */}
          <div style={{ lineHeight: 1 }}>
            <div
              style={{
                display: 'flex',
                alignItems: 'baseline',
                gap: '8px',
              }}
            >
              <span
                style={{
                  fontSize: '0.95rem',
                  fontWeight: 700,
                  color: '#ffffff',
                  letterSpacing: '-0.01em',
                }}
              >
                Energy &amp; Safety
              </span>
              <span
                style={{
                  fontSize: '0.85rem',
                  fontWeight: 400,
                  color: '#94a3b8',
                }}
              >
                Incident Analysis
              </span>
            </div>
          </div>
        </div>

        {/* Spacer */}
        <div style={{ flex: 1 }} />

        {/* Decision Support badge */}
        <span
          style={{
            padding: '3px 10px',
            borderRadius: '20px',
            border: '1px solid rgba(20,184,166,0.4)',
            backgroundColor: 'rgba(20,184,166,0.1)',
            color: '#5eead4',
            fontSize: '0.72rem',
            fontWeight: 600,
            letterSpacing: '0.04em',
            textTransform: 'uppercase' as const,
          }}
        >
          Decision Support
        </span>
      </header>

      {/* ── Safety strip ── */}
      <div
        style={{
          backgroundColor: '#0a0f1e',
          borderBottom: '1px solid rgba(20,184,166,0.2)',
          padding: '8px 32px',
          display: 'flex',
          alignItems: 'center',
          gap: '10px',
        }}
      >
        <span
          style={{
            display: 'inline-block',
            width: '6px',
            height: '6px',
            borderRadius: '50%',
            backgroundColor: '#14b8a6',
            flexShrink: 0,
          }}
        />
        <span
          style={{
            fontSize: '0.78rem',
            color: '#94a3b8',
            letterSpacing: '0.01em',
          }}
        >
          Decision-support prototype — no autonomous industrial control actions are permitted.
        </span>
      </div>

      {/* ── Content shell ── */}
      <div
        style={{
          flex: 1,
          maxWidth: '1560px',
          width: '100%',
          margin: '0 auto',
          padding: '32px 32px 48px',
          boxSizing: 'border-box',
        }}
      >

        {/* ── Dashboard heading ── */}
        <div style={{ marginBottom: '28px' }}>
          <h1
            style={{
              fontSize: '1.5rem',
              fontWeight: 700,
              color: '#0f172a',
              letterSpacing: '-0.02em',
              marginBottom: '6px',
            }}
          >
            Incident Analysis Dashboard
          </h1>
          <p
            style={{
              fontSize: '0.9rem',
              color: '#475569',
            }}
          >
            AI-powered analysis, risk classification, and decision support for energy operations.
          </p>
        </div>

        {/* ── Demo Scenarios ── */}
        <div style={{ marginBottom: '24px' }}>
          <div style={cardStyle}>
            <DemoScenarios onLoad={setLoadedScenario} />
          </div>
        </div>

        {/* ── Main two-column layout ── */}
        <div
          style={{
            display: 'flex',
            flexWrap: 'wrap',
            gap: '24px',
            marginBottom: '24px',
          }}
        >
          {/* Left column — sensor input */}
          <section
            aria-label="Analysis input"
            style={{
              ...cardStyle,
              flex: '1 1 380px',
            }}
          >
            <h2
              style={{
                fontSize: '0.9rem',
                fontWeight: 700,
                color: '#0f172a',
                letterSpacing: '0.02em',
                textTransform: 'uppercase' as const,
                marginBottom: '20px',
                paddingBottom: '12px',
                borderBottom: '1px solid #e2e8f0',
              }}
            >
              Sensor Input
            </h2>
            <AnalysisForm
              loading={loading}
              error={error}
              onSubmit={submit}
              loadedScenario={loadedScenario}
            />
          </section>

          {/* Right column — analysis result */}
          <section
            aria-label="Analysis result"
            style={{
              ...cardStyle,
              flex: '1 1 380px',
            }}
          >
            <h2
              style={{
                fontSize: '0.9rem',
                fontWeight: 700,
                color: '#0f172a',
                letterSpacing: '0.02em',
                textTransform: 'uppercase' as const,
                marginBottom: '20px',
                paddingBottom: '12px',
                borderBottom: '1px solid #e2e8f0',
              }}
            >
              Analysis Result
            </h2>
            <ResultPanel result={result} />
          </section>
        </div>

        {/* ── Sensor chart — full width, conditional ── */}
        {lastSuccessfulSamples !== null && (
          <div style={{ marginBottom: '24px' }}>
            <section
              aria-label="P-TPT sensor chart"
              style={cardStyle}
            >
              <h2
                style={{
                  fontSize: '0.9rem',
                  fontWeight: 700,
                  color: '#0f172a',
                  letterSpacing: '0.02em',
                  textTransform: 'uppercase' as const,
                  marginBottom: '20px',
                  paddingBottom: '12px',
                  borderBottom: '1px solid #e2e8f0',
                }}
              >
                P-TPT Sensor Reading
              </h2>
              <SensorChart samples={lastSuccessfulSamples} />
            </section>
          </div>
        )}

        {/* ── AI Incident Analyst Chat — full width ── */}
        <div style={{ marginBottom: '24px' }}>
          <div style={cardStyle}>
            <AgentChat />
          </div>
        </div>

        {/* ── Incident History — full width ── */}
        <div>
          <div style={cardStyle}>
            <IncidentTable
              incidents={incidents}
              total={total}
              loading={incLoading}
              error={incError}
              onRefresh={reloadIncidents}
              onRowUpdate={updateRow}
            />
          </div>
        </div>

      </div>
    </div>
  )
}

export default App
