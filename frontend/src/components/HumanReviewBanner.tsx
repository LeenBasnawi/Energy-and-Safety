/**
 * HumanReviewBanner.tsx
 * =====================
 * Non-dismissable safety banner displayed when human review is required.
 *
 * SAFETY REQUIREMENTS
 * -------------------
 * - Wording is STATIC frontend text — never derived from the API summary.
 * - Non-dismissable: no close button, no acknowledge action.
 * - No autonomous-control wording.
 * - Does not instruct the system to shut down, isolate, evacuate, or change
 *   operating parameters.
 * - Meaning must be understandable without colour alone (prefix labels used).
 * - HIGH banner is visually stronger than MEDIUM.
 * - If required === true with LOW (unexpected but valid API state), a
 *   conservative generic message is shown rather than silently hiding it.
 */

import type { AnalyseResponse } from '../api/types'

type RiskLevel = AnalyseResponse['risk_level']

interface HumanReviewBannerProps {
  required: boolean
  riskLevel: RiskLevel
}

interface BannerConfig {
  prefix: string
  message: string
  backgroundColor: string
  color: string
  border: string
  fontWeight: React.CSSProperties['fontWeight']
}

const BANNER_CONFIG: Record<RiskLevel, BannerConfig> = {
  LOW: {
    prefix: 'Note:',
    message:
      'Human review is required. Verify conditions before any action is taken.',
    backgroundColor: '#eff6ff', // light blue — conservative, not an alarm colour
    color: '#1e40af',
    border: '#93c5fd',
    fontWeight: 'normal',
  },
  MEDIUM: {
    prefix: 'Human review required —',
    message:
      'This AI risk signal requires operator verification before any action is taken.',
    backgroundColor: '#fef3c7',
    color: '#92400e',
    border: '#fcd34d',
    fontWeight: 600,
  },
  HIGH: {
    prefix: 'URGENT:',
    message:
      'Immediate human review required. Do not act on this signal alone — escalate to an authorised operator or safety engineer.',
    backgroundColor: '#fee2e2',
    color: '#991b1b',
    border: '#fca5a5',
    fontWeight: 700,
  },
}

export function HumanReviewBanner({ required, riskLevel }: HumanReviewBannerProps) {
  if (!required) return null

  const cfg = BANNER_CONFIG[riskLevel]

  return (
    <div
      role="alert"
      aria-live="assertive"
      style={{
        display: 'block',
        alignItems: 'flex-start',
        gap: '8px',
        padding: '12px 16px',
        borderRadius: '6px',
        border: `1px solid ${cfg.border}`,
        backgroundColor: cfg.backgroundColor,
        color: cfg.color,
        fontWeight: cfg.fontWeight,
        fontSize: riskLevel === 'HIGH' ? '1rem' : '0.9rem',
        lineHeight: 1.5,
        marginTop: '16px',
      }}
    >
      <span style={{ flexShrink: 0, fontWeight: 700 }}>{cfg.prefix}</span>{' '}
      <span>{cfg.message}</span>
    </div>
  )
}
