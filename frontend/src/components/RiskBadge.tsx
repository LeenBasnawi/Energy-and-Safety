/**
 * RiskBadge.tsx
 * =============
 * Read-only badge displaying the current risk level.
 *
 * - Colour distinguishes LOW (green) / MEDIUM (amber) / HIGH (red).
 * - The text LOW / MEDIUM / HIGH is always visible — meaning does not
 *   rely on colour alone.
 * - No interaction; no onClick, no dismiss.
 */

import type { AnalyseResponse } from '../api/types'
import { RISK_COLORS } from '../utils/riskColor'

type RiskLevel = AnalyseResponse['risk_level']

interface RiskBadgeProps {
  riskLevel: RiskLevel
}

const RISK_LABEL: Record<RiskLevel, string> = {
  LOW: 'LOW',
  MEDIUM: 'MEDIUM',
  HIGH: 'HIGH',
}

export function RiskBadge({ riskLevel }: RiskBadgeProps) {
  const colors = RISK_COLORS[riskLevel]

  return (
    <span
      style={{
        display: 'inline-block',
        padding: '2px 10px',
        borderRadius: '12px',
        border: `1px solid ${colors.border}`,
        backgroundColor: colors.background,
        color: colors.color,
        fontWeight: 700,
        fontSize: '0.85rem',
        letterSpacing: '0.03em',
        userSelect: 'none',
      }}
      aria-label={`Risk level: ${RISK_LABEL[riskLevel]}`}
    >
      {RISK_LABEL[riskLevel]}
    </span>
  )
}
