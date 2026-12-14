/**
 * ResultPanel.tsx
 * ===============
 * Displays the full response from POST /api/analyse.
 *
 * Shows the ten assessment fields and summarizes optional sensor diagnostics
 * separately. The frontend preserves the risk and incident status from the API.
 *
 * Safety notes
 * ------------
 * - Recommended actions are read-only text — never buttons or controls.
 * - autonomous_action_allowed row is always visible when a result exists.
 * - HumanReviewBanner is rendered via the existing component; its wording
 *   is not duplicated here.
 * - No shutdown, isolation, evacuation, or setpoint controls.
 */

import { DiagnosticEvidencePanel } from './DiagnosticEvidencePanel'
import type { AnalyseResponse } from '../api/types'
import { HumanReviewBanner } from './HumanReviewBanner'
import { RiskBadge } from './RiskBadge'

interface ResultPanelProps {
  result: AnalyseResponse | null
}

// ---------------------------------------------------------------------------
// Shared styles
// ---------------------------------------------------------------------------

const sectionStyle: React.CSSProperties = {
  marginBottom: '20px',
}

const sectionHeadingStyle: React.CSSProperties = {
  fontSize: '0.8rem',
  fontWeight: 700,
  letterSpacing: '0.07em',
  textTransform: 'uppercase',
  color: '#6b7280',
  marginBottom: '6px',
}

const valueStyle: React.CSSProperties = {
  fontSize: '0.95rem',
  color: '#1f2328',
}

const monoValueStyle: React.CSSProperties = {
  ...valueStyle,
  fontFamily: 'monospace',
}

const listStyle: React.CSSProperties = {
  margin: '4px 0 0 0',
  paddingLeft: '20px',
}

const listItemStyle: React.CSSProperties = {
  fontSize: '0.9rem',
  color: '#374151',
  marginBottom: '4px',
  lineHeight: 1.5,
}

const dividerStyle: React.CSSProperties = {
  border: 'none',
  borderTop: '1px solid #e5e7eb',
  margin: '16px 0',
}

const safetyBoxStyle: React.CSSProperties = {
  padding: '10px 14px',
  borderRadius: '4px',
  border: '1px solid #e5e7eb',
  backgroundColor: '#f7f8fa',
  fontSize: '0.85rem',
  color: '#374151',
}

// ---------------------------------------------------------------------------
// Helper: format risk_probability as a readable percentage
// ---------------------------------------------------------------------------

function formatProbability(p: number): string {
  return `${(p * 100).toFixed(1)}%`
}

/** Strip Markdown bold markers (**) from a summary string for plain-text display. */
function stripBold(text: string): string {
  return text.replaceAll('**', '')
}

// ---------------------------------------------------------------------------
// Empty state
// ---------------------------------------------------------------------------

function EmptyState() {
  return (
    <div
      style={{
        padding: '32px 16px',
        textAlign: 'center',
        color: '#9ca3af',
        fontSize: '0.95rem',
        border: '1px dashed #d1d5db',
        borderRadius: '6px',
      }}
    >
      <p style={{ margin: 0 }}>
        Analysis results will appear here after sensor data is submitted.
      </p>
    </div>
  )
}

// ---------------------------------------------------------------------------
// ResultPanel
// ---------------------------------------------------------------------------

export function ResultPanel({ result }: ResultPanelProps) {
  if (result === null) {
    return <EmptyState />
  }

  return (
    <div>

      {/* ── 1. HumanReviewBanner — rendered via existing component ── */}
      <HumanReviewBanner
        required={result.human_review_required}
        riskLevel={result.risk_level}
      />

      {/* ── 2. Risk level + incident status header row ── */}
      <div
        style={{
          display: 'flex',
          alignItems: 'center',
          gap: '12px',
          marginBottom: '20px',
          flexWrap: 'wrap',
        }}
      >
        <RiskBadge riskLevel={result.risk_level} />
        <span style={{ ...monoValueStyle, fontSize: '0.9rem', color: '#6b7280' }}>
          {result.incident_status}
        </span>
      </div>

      {/* ── 3. Model prediction + risk probability ── */}
      <div style={sectionStyle}>
        <div style={sectionHeadingStyle}>
          {result.diagnostic_evidence ? 'Model 1 \u2014 Predictive Assessment' : 'Model prediction'}
        </div>
        <div style={valueStyle}>
          <strong>{result.model_prediction}</strong>
          {' '}
          <span style={{ color: '#6b7280', fontSize: '0.875rem' }}>
            (risk probability: {formatProbability(result.risk_probability)})
          </span>
        </div>
      </div>

      <hr style={dividerStyle} />

      {/* ── 4. Summary ── */}
      <div style={sectionStyle}>
        <div style={sectionHeadingStyle}>Summary</div>
        <p style={{ ...valueStyle, margin: 0, lineHeight: 1.6 }}>
          {stripBold(result.summary)}
        </p>
      </div>

      <hr style={dividerStyle} />

      {/* ── 5. Evidence ── */}
      <div style={sectionStyle}>
        <div style={sectionHeadingStyle}>Evidence</div>
        {result.evidence.length === 0 ? (
          <p style={{ ...valueStyle, color: '#9ca3af', margin: 0 }}>
            No supporting evidence returned.
          </p>
        ) : (
          <ul style={listStyle}>
            {result.evidence.map((item, i) => (
              <li key={i} style={listItemStyle}>
                {item}
              </li>
            ))}
          </ul>
        )}
      </div>

      <hr style={dividerStyle} />

      {result.diagnostic_evidence && (
        <>
          <DiagnosticEvidencePanel evidence={result.diagnostic_evidence} />
          <hr style={dividerStyle} />
        </>
      )}

      {/* ── 6. Recommended actions (read-only ordered list) ── */}
      <div style={sectionStyle}>
        <div style={sectionHeadingStyle}>Recommended actions</div>
        {result.recommended_actions.length === 0 ? (
          <p style={{ ...valueStyle, color: '#9ca3af', margin: 0 }}>
            No recommended actions returned.
          </p>
        ) : (
          <ol style={listStyle}>
            {result.recommended_actions.map((action, i) => (
              <li key={i} style={listItemStyle}>
                {action}
              </li>
            ))}
          </ol>
        )}
      </div>

      <hr style={dividerStyle} />

      {/* ── 7. Human review required (explicit field, all 10 represented) ── */}
      <div style={sectionStyle}>
        <div style={sectionHeadingStyle}>Human review required</div>
        <div style={valueStyle}>
          {result.human_review_required ? 'Yes' : 'No'}
        </div>
      </div>

      {/* ── 8. autonomous_action_allowed — always visible safety row ── */}
      <div style={safetyBoxStyle}>
        <div style={{ fontWeight: 700, marginBottom: '4px', fontSize: '0.85rem' }}>
          autonomous_action_allowed:{' '}
          <span style={{ fontFamily: 'monospace' }}>
            {String(result.autonomous_action_allowed)}
          </span>
        </div>
        <div>
          AI risk signal — decision support only. This system does not issue
          autonomous safety commands. All consequential decisions require
          authorised human approval.
        </div>
      </div>

      {/* ── 9. Model version footnote ── */}
      <div
        style={{
          marginTop: '12px',
          fontSize: '0.78rem',
          color: '#9ca3af',
          textAlign: 'right',
        }}
      >
        Model: {result.model_version}
      </div>

    </div>
  )
}
