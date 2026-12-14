/**
 * AnalysisForm.tsx
 * ================
 * Input form for POST /api/analyse.
 *
 * Responsibilities
 * ----------------
 * - Accept P-TPT sensor samples (comma/space/tab/newline-separated numbers)
 * - Accept optional operational context fields
 * - Parse and validate sensor samples before submitting
 * - Display a single inline error (local parse error takes priority over API error)
 * - Disable the Analyse button while loading
 *
 * Safety note
 * -----------
 * This form only submits sensor data and context for analysis.
 * It contains no shutdown, isolation, evacuation, setpoint, or
 * autonomous-control inputs.
 */

import { useEffect, useState } from 'react'
import type { AnalyseRequest } from '../api/types'

interface AnalysisFormProps {
  loading: boolean
  error: string | null
  onSubmit: (request: AnalyseRequest) => Promise<void>
  /** When set, populates all form fields from the given payload. Does not auto-submit. */
  loadedScenario?: AnalyseRequest | null
}

// ---------------------------------------------------------------------------
// Sensor sample parser
// ---------------------------------------------------------------------------

interface ParseResult {
  samples: number[]
  parseError: string | null
}

function parseSamples(raw: string): ParseResult {
  const trimmed = raw.trim()

  if (trimmed.length === 0) {
    return {
      samples: [],
      parseError: 'Enter P-TPT sensor samples before analysis.',
    }
  }

  // Split on any combination of commas, spaces, tabs, and newlines.
  const tokens = trimmed.split(/[\s,]+/).filter((t) => t.length > 0)

  if (tokens.length === 0) {
    return {
      samples: [],
      parseError: 'Enter P-TPT sensor samples before analysis.',
    }
  }

  const samples: number[] = []
  for (const token of tokens) {
    const n = Number(token)
    if (!Number.isFinite(n)) {
      return {
        samples: [],
        parseError: 'Sensor samples must contain numbers only.',
      }
    }
    samples.push(n)
  }

  return { samples, parseError: null }
}

// ---------------------------------------------------------------------------
// Shared label style
// ---------------------------------------------------------------------------

const labelStyle: React.CSSProperties = {
  display: 'block',
  marginBottom: '4px',
  fontWeight: 600,
  fontSize: '0.875rem',
  color: '#374151',
}

const inputStyle: React.CSSProperties = {
  width: '100%',
  padding: '8px 10px',
  border: '1px solid #d1d5db',
  borderRadius: '4px',
  fontSize: '0.9rem',
  fontFamily: 'inherit',
  boxSizing: 'border-box',
}

const fieldGroupStyle: React.CSSProperties = {
  marginBottom: '14px',
}

const hintStyle: React.CSSProperties = {
  display: 'block',
  marginTop: '3px',
  fontSize: '0.78rem',
  color: '#6b7280',
}

// ---------------------------------------------------------------------------
// Component
// ---------------------------------------------------------------------------

export function AnalysisForm({ loading, error, onSubmit, loadedScenario }: AnalysisFormProps) {
  const [demoId, setDemoId] = useState<string | undefined>()
  const [rawSamples, setRawSamples] = useState<string>('')
  const [wellId, setWellId] = useState<string>('')
  const [recentAlarm, setRecentAlarm] = useState<string>('')
  const [maintenanceContext, setMaintenanceContext] = useState<string>('')
  const [operatorNote, setOperatorNote] = useState<string>('')
  const [parseError, setParseError] = useState<string | null>(null)

  // Populate form fields when a demo scenario payload is loaded.
  // Does not auto-submit — the user must click Analyse.
  useEffect(() => {
    if (!loadedScenario) return
    setDemoId(loadedScenario.diagnostic_scenario_id)
    setRawSamples(loadedScenario.p_tpt_samples.join(', '))
    setWellId(loadedScenario.well_id ?? '')
    setRecentAlarm(loadedScenario.recent_alarm ?? '')
    setMaintenanceContext(loadedScenario.maintenance_context ?? '')
    setOperatorNote(loadedScenario.operator_note ?? '')
    setParseError(null)
  }, [loadedScenario])

  // Local parse error takes priority; fall back to API error from props.
  const displayError = parseError ?? error

  async function handleSubmit(e: React.FormEvent<HTMLFormElement>) {
    e.preventDefault()

    const { samples, parseError: pe } = parseSamples(rawSamples)

    if (pe !== null) {
      setParseError(pe)
      return
    }

    // Valid input — clear any previous local error before calling onSubmit.
    setParseError(null)

    const request: AnalyseRequest = {
      ...(demoId && { diagnostic_scenario_id: demoId }),
      p_tpt_samples: samples,
      well_id: wellId.trim() || null,
      recent_alarm: recentAlarm.trim() || null,
      maintenance_context: maintenanceContext.trim() || null,
      operator_note: operatorNote.trim() || null,
    }

    await onSubmit(request)
  }

  return (
    <form onSubmit={handleSubmit} noValidate>

      {/* ── Sensor samples ── */}
      <div style={fieldGroupStyle}>
        <label htmlFor="p_tpt_samples" style={labelStyle}>
          P-TPT Sensor Samples <span style={{ color: '#dc2626' }}>*</span>
        </label>
        <textarea
          id="p_tpt_samples"
          name="p_tpt_samples"
          rows={6}
          value={rawSamples}
          onChange={(e) => {
            setDemoId(undefined)
            setRawSamples(e.target.value)
            // Clear local parse error as soon as the user edits the field.
            if (parseError) setParseError(null)
          }}
          placeholder="Paste numbers separated by commas, spaces, or new lines&#10;e.g. 10234.5, 10198.2, 10251.0 ..."
          style={{ ...inputStyle, fontFamily: 'monospace', resize: 'vertical' }}
          disabled={loading}
        />
        <span style={hintStyle}>
          Minimum 60 samples (ideally 600 at 1 Hz for a 10-minute window).
          No imputation — provide clean values only.
        </span>
      </div>

      {/* ── Well ID ── */}
      <div style={fieldGroupStyle}>
        <label htmlFor="well_id" style={labelStyle}>
          Well ID <span style={hintStyle as React.CSSProperties}>optional</span>
        </label>
        <input
          id="well_id"
          name="well_id"
          type="text"
          value={wellId}
          onChange={(e) => {
            setDemoId(undefined)
            setWellId(e.target.value)
          }}
          placeholder="e.g. WELL-00003"
          style={inputStyle}
          disabled={loading}
        />
      </div>

      {/* ── Recent alarm ── */}
      <div style={fieldGroupStyle}>
        <label htmlFor="recent_alarm" style={labelStyle}>
          Recent Alarm <span style={hintStyle as React.CSSProperties}>optional</span>
        </label>
        <input
          id="recent_alarm"
          name="recent_alarm"
          type="text"
          value={recentAlarm}
          onChange={(e) => setRecentAlarm(e.target.value)}
          placeholder="e.g. pressure fluctuation warning"
          style={inputStyle}
          disabled={loading}
        />
      </div>

      {/* ── Maintenance context ── */}
      <div style={fieldGroupStyle}>
        <label htmlFor="maintenance_context" style={labelStyle}>
          Maintenance Context <span style={hintStyle as React.CSSProperties}>optional</span>
        </label>
        <textarea
          id="maintenance_context"
          name="maintenance_context"
          rows={2}
          value={maintenanceContext}
          onChange={(e) => setMaintenanceContext(e.target.value)}
          placeholder="Recent maintenance notes relevant to this well"
          style={{ ...inputStyle, resize: 'vertical' }}
          disabled={loading}
        />
      </div>

      {/* ── Operator note ── */}
      <div style={fieldGroupStyle}>
        <label htmlFor="operator_note" style={labelStyle}>
          Operator Note <span style={hintStyle as React.CSSProperties}>optional</span>
        </label>
        <input
          id="operator_note"
          name="operator_note"
          type="text"
          value={operatorNote}
          onChange={(e) => setOperatorNote(e.target.value)}
          placeholder="e.g. unstable pressure trend observed"
          style={inputStyle}
          disabled={loading}
        />
      </div>

      {/* ── Inline error area ── */}
      {displayError && (
        <div
          role="alert"
          style={{
            padding: '10px 14px',
            marginBottom: '14px',
            borderRadius: '4px',
            border: '1px solid #fca5a5',
            backgroundColor: '#fee2e2',
            color: '#991b1b',
            fontSize: '0.875rem',
          }}
        >
          {displayError}
        </div>
      )}

      {/* ── Submit ── */}
      <button
        type="submit"
        disabled={loading}
        style={{
          padding: '10px 24px',
          backgroundColor: loading ? '#9ca3af' : '#1d4ed8',
          color: '#ffffff',
          border: 'none',
          borderRadius: '4px',
          fontSize: '0.95rem',
          fontWeight: 600,
          cursor: loading ? 'not-allowed' : 'pointer',
          width: '100%',
        }}
      >
        {loading ? 'Analysing…' : 'Analyse'}
      </button>

    </form>
  )
}
