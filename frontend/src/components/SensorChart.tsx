/**
 * SensorChart.tsx
 * ===============
 * Observational P-TPT sensor time-series chart.
 *
 * Renders the exact sample array submitted with a successful analysis request.
 * Does not classify, threshold, smooth, downsample, or rescale values.
 * Does not imply control authority.
 *
 * Props
 * -----
 *   samples — number[]  exact p_tpt_samples from a successful AnalyseRequest
 */

import { useMemo } from 'react'
import {
  ResponsiveContainer,
  LineChart,
  Line,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
} from 'recharts'

interface SensorChartProps {
  samples: number[]
}

// ---------------------------------------------------------------------------
// Visually-hidden style (accessible but off-screen)
// ---------------------------------------------------------------------------

const visuallyHidden: React.CSSProperties = {
  position: 'absolute',
  width: 1,
  height: 1,
  overflow: 'hidden',
  clip: 'rect(0,0,0,0)',
  whiteSpace: 'nowrap',
}

// ---------------------------------------------------------------------------
// Component
// ---------------------------------------------------------------------------

export function SensorChart({ samples }: SensorChartProps) {
  // Convert to { t: index (seconds), v: value (kPa) }
  // useMemo must be called unconditionally before any early return (Rules of Hooks).
  const data = useMemo(
    () => samples.map((v, i) => ({ t: i, v })),
    [samples],
  )

  // Guard: safe fallback for empty array (should not occur in normal flow)
  if (samples.length === 0) {
    return (
      <p style={{ color: '#57606a', fontSize: '0.875rem', margin: 0 }}>
        No sensor samples to display.
      </p>
    )
  }

  const minVal = Math.min(...samples)
  const maxVal = Math.max(...samples)

  return (
    <figure aria-label="P-TPT sensor readings chart" style={{ margin: 0 }}>
      {/* Accessible text alternative — visually hidden, screen-reader visible */}
      <figcaption style={visuallyHidden}>
        P-TPT sensor time series. {samples.length} samples submitted.
        Minimum: {minVal.toFixed(1)} kPa. Maximum: {maxVal.toFixed(1)} kPa.
      </figcaption>

      <ResponsiveContainer width="100%" height={260}>
        <LineChart
          data={data}
          margin={{ top: 8, right: 16, bottom: 28, left: 16 }}
        >
          <CartesianGrid strokeDasharray="3 3" stroke="#e5e7eb" />

          <XAxis
            dataKey="t"
            tickCount={7}
            interval="preserveStartEnd"
            tick={{ fontSize: 11 }}
            label={{
              value: 'Time (s)',
              position: 'insideBottom',
              offset: -12,
              style: { fontSize: 11 },
            }}
          />

          <YAxis
            domain={['auto', 'auto']}
            width={72}
            tick={{ fontSize: 11 }}
            label={{
              value: 'P-TPT (kPa)',
              angle: -90,
              position: 'insideLeft',
              offset: 8,
              style: { fontSize: 11 },
            }}
          />

          <Tooltip
            formatter={(value) =>
              typeof value === 'number'
                ? [`${value.toFixed(1)} kPa`, 'P-TPT']
                : [String(value), 'P-TPT']
            }
            labelFormatter={(label) => `t = ${label} s`}
          />

          <Line
            type="linear"
            dataKey="v"
            stroke="#3b82d4"
            strokeWidth={1.5}
            dot={false}
            isAnimationActive={false}
          />
        </LineChart>
      </ResponsiveContainer>
    </figure>
  )
}
