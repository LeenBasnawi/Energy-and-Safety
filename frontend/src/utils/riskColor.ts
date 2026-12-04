/**
 * riskColor.ts
 * ============
 * Typed colour tokens for LOW / MEDIUM / HIGH risk levels.
 *
 * Values are CSS-compatible and suitable for React inline styles.
 * No Tailwind or other styling dependency.
 */

import type { AnalyseResponse } from '../api/types'

type RiskLevel = AnalyseResponse['risk_level']

interface RiskColors {
  /** Background fill for the badge / banner. */
  background: string
  /** Foreground text colour. */
  color: string
  /** Border colour. */
  border: string
}

export const RISK_COLORS: Record<RiskLevel, RiskColors> = {
  LOW: {
    background: '#d1fae5', // light green
    color: '#065f46',      // dark green
    border: '#6ee7b7',
  },
  MEDIUM: {
    background: '#fef3c7', // light amber
    color: '#92400e',      // dark amber
    border: '#fcd34d',
  },
  HIGH: {
    background: '#fee2e2', // light red
    color: '#991b1b',      // dark red
    border: '#fca5a5',
  },
}
