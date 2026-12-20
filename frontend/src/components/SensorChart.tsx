import { Icon } from './Icon'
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

  return <section className="card pad" id="sensors">
    <div className="bar">
      <h2><Icon name="pulse" />Sensor Data</h2>
      <span className="badge"><i />P-TPT</span>
    </div>
    <p className="sub">Current analysis window{samples.length ? ' · ' + samples.length + ' samples' : ''}</p>
    {samples.length === 0 ? <div className="chart-empty">
      <Icon name="sensor" size={30} />
      <strong>Awaiting analysis</strong>
      Run an analysis to view the pressure trace.
    </div> :
    <figure aria-label="P-TPT sensor readings chart" style={{ margin: 0 }}>
      {/* Accessible text alternative — visually hidden, screen-reader visible */}
      <figcaption style={visuallyHidden}>
        P-TPT sensor time series. {samples.length} samples submitted.
        Minimum: {Math.min(...samples).toFixed(1)} kPa. Maximum: {Math.max(...samples).toFixed(1)} kPa.
      </figcaption>

      <ResponsiveContainer width="100%" height={186}>
        <LineChart
          data={data}
          margin={{ top: 14, right: 16, bottom: 20, left: 0 }}
        >
          <CartesianGrid strokeDasharray="3 3" stroke="#e5e7eb" />

          <XAxis
            dataKey="t"
            type="number"
            domain={[0, 'dataMax']}
            allowDecimals={false}
            minTickGap={24}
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
            width={74}
            tickFormatter={v => Intl.NumberFormat('en', { notation: 'compact', maximumFractionDigits: 2 }).format(v)}
            tick={{ fontSize: 11 }}
            label={{
              value: 'P-TPT (kPa)',
              angle: -90,
              position: 'insideLeft',
              offset: 8,
              style: { fontSize: 11 },
            }}
          />

          <Tooltip contentStyle={{ borderRadius: 10, borderColor: "#dbe6ec" }}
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
            stroke="#008b95"
            strokeWidth={1.5}
            dot={false}
            isAnimationActive={false}
          />
        </LineChart>
      </ResponsiveContainer>
    </figure>
    }
  </section>
}
