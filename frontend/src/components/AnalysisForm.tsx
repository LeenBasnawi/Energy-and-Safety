import { Icon } from './Icon'
import { DemoScenarios } from './DemoScenarios'
import { useState } from 'react'
import type { AnalyseRequest } from '../api/types'

interface AnalysisFormProps {
  loading: boolean
  error: string | null
  onSubmit: (request: AnalyseRequest) => Promise<void>
}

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

export function AnalysisForm({ loading, error, onSubmit }: AnalysisFormProps) {
  const [demoId, setDemoId] = useState<string | undefined>()
  const [rawSamples, setRawSamples] = useState<string>('')
  const [wellId, setWellId] = useState<string>('')
  const [recentAlarm, setRecentAlarm] = useState<string>('')
  const [maintenanceContext, setMaintenanceContext] = useState<string>('')
  const [operatorNote, setOperatorNote] = useState<string>('')
  const [parseError, setParseError] = useState<string | null>(null)

  function loadScenario(loadedScenario: AnalyseRequest) {
    setDemoId(loadedScenario.diagnostic_scenario_id)
    setRawSamples(loadedScenario.p_tpt_samples.join(', '))
    setWellId(loadedScenario.well_id ?? '')
    setRecentAlarm(loadedScenario.recent_alarm ?? '')
    setMaintenanceContext(loadedScenario.maintenance_context ?? '')
    setOperatorNote(loadedScenario.operator_note ?? '')
    setParseError(null)
  }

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

  return <section className="card pad" id="analysis">
    <h2><Icon name="sliders" />Incident Analysis</h2>
    <DemoScenarios onLoad={loadScenario} selected={demoId} />
    <form onSubmit={handleSubmit} noValidate>
      <fieldset disabled={loading}>
        <label className="full">P-TPT Samples <span>60 minimum · 600 at 1 Hz recommended</span>
          <textarea id="p_tpt_samples" name="p_tpt_samples" rows={2} value={rawSamples}
            placeholder="Paste pressure readings separated by commas or spaces"
            onChange={e => {
              setDemoId(undefined)
              setRawSamples(e.target.value)
              if (parseError) setParseError(null)
            }} />
        </label>
        <label>Well ID<input id="well_id" value={wellId} placeholder="Optional" onChange={e => {
          setDemoId(undefined)
          setWellId(e.target.value)
        }} /></label>
        <label>Recent Alarm<input id="recent_alarm" value={recentAlarm} placeholder="Optional" onChange={e => setRecentAlarm(e.target.value)} /></label>
        <label>Maintenance Context<textarea rows={1} id="maintenance_context" value={maintenanceContext} placeholder="Optional" onChange={e => setMaintenanceContext(e.target.value)} /></label>
        <label>Operator Note<input id="operator_note" value={operatorNote} placeholder="Optional" onChange={e => setOperatorNote(e.target.value)} /></label>
      </fieldset>
      {displayError && <p role="alert">{displayError}</p>}
      <button className="primary run" type="submit" disabled={loading}><Icon name="play" size={16} />
        {loading ? 'Analysing…' : 'Run Analysis'}
      </button>
    </form>
  </section>
}
