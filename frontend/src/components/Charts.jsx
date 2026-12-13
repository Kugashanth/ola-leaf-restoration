import React from 'react'

/** Small dependency-free SVG charts. */

export function Histogram({ before, after, height = 140 }) {
  const W = 512, H = height
  const norm = (h) => { const m = Math.max(...h.slice(1, 255), 1); return h.map((v) => Math.min(v / m, 1)) }
  const path = (h) => {
    const n = norm(h)
    return 'M0,' + H + n.map((v, i) => ` L${i * 2},${H - v * (H - 8)}`).join('') + ` L${W},${H} Z`
  }
  return (
    <svg viewBox={`-4 0 ${W + 14} ${H + 18}`} className="chart">
      {before && <path d={path(before)} fill="#8c4a2f" fillOpacity=".35" stroke="#8c4a2f" strokeWidth="1" />}
      {after && <path d={path(after)} fill="#3d7ea6" fillOpacity=".35" stroke="#3d7ea6" strokeWidth="1" />}
      <line x1="0" y1={H} x2={W} y2={H} stroke="#9a8a74" />
      {[0, 64, 128, 192, 255].map((x) => <text key={x} x={x * 2} y={H + 14} fontSize="11" textAnchor={x === 0 ? 'start' : x === 255 ? 'end' : 'middle'}>{x}</text>)}
    </svg>
  )
}

export function Profile({ profile, lines = [], height = 140 }) {
  if (!profile?.length) return null
  const W = 300, H = profile.length
  const m = Math.max(...profile, 1)
  const pts = profile.map((v, i) => `${(v / m) * (W - 10)},${i}`).join(' ')
  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="chart profile" preserveAspectRatio="none" style={{ height }}>
      {lines.map((l, i) => (
        <rect key={i} x="0" y={l.y0} width={W} height={l.y1 - l.y0} fill={i % 2 ? '#3d7ea6' : '#c98b2b'} fillOpacity=".15" />
      ))}
      <polyline points={pts} fill="none" stroke="#3a2414" strokeWidth="1.5" vectorEffect="non-scaling-stroke" />
    </svg>
  )
}

export function Bars({ items, max, unit = '', color = '#8c4a2f', highlight }) {
  const m = max ?? Math.max(...items.map((d) => d.value), 1)
  return (
    <div className="bars">
      {items.map((d) => (
        <div className="bar-row" key={d.label}>
          <span className="bar-label">{d.label}</span>
          <div className="bar-track">
            <div className="bar-fill" style={{ width: `${(d.value / m) * 100}%`, background: d.label === highlight ? '#3d7ea6' : color }} />
          </div>
          <span className="bar-val">{d.value}{unit}</span>
        </div>
      ))}
    </div>
  )
}

export function GroupedBars({ groups, series, colors, max = 100, height = 220 }) {
  // groups: [{label, values:[..]}], series: names
  const W = 640, H = height, pad = 28
  const gw = (W - pad) / groups.length
  const bw = (gw - 14) / series.length
  return (
    <svg viewBox={`0 -10 ${W} ${H + 50}`} className="chart">
      {[0, 25, 50, 75, 100].map((t) => (
        <g key={t}>
          <line x1={pad} x2={W} y1={H - (t / max) * H} y2={H - (t / max) * H} stroke="#e6dccb" />
          <text x={pad - 4} y={H - (t / max) * H + 4} fontSize="10" textAnchor="end">{t}</text>
        </g>
      ))}
      {groups.map((g, gi) => (
        <g key={g.label} transform={`translate(${pad + gi * gw + 7},0)`}>
          {g.values.map((v, si) => (
            <g key={si}>
              <rect x={si * bw} y={H - (v / max) * H} width={bw - 2} height={(v / max) * H} fill={colors[si]} rx="2">
                <title>{`${g.label} · ${series[si]}: ${v.toFixed(1)}`}</title>
              </rect>
            </g>
          ))}
          <text x={(gw - 14) / 2} y={H + 16} fontSize="11" textAnchor="middle">{g.label}</text>
        </g>
      ))}
      {series.map((s, i) => (
        <g key={s} transform={`translate(${pad + i * 90},${H + 30})`}>
          <rect width="10" height="10" fill={colors[i]} y="-9" /><text x="14" fontSize="11">{s}</text>
        </g>
      ))}
    </svg>
  )
}
