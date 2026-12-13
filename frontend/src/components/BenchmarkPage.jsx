import React, { useEffect, useState } from 'react'
import { api } from '../api.js'
import { GroupedBars, Bars } from './Charts.jsx'

const COLORS = ['#3d7ea6', '#c98b2b', '#8c4a2f']

export default function BenchmarkPage() {
  const [b, setB] = useState(null)
  const [err, setErr] = useState('')
  useEffect(() => { api.benchmark().then(setB).catch((e) => setErr(e.message)) }, [])
  if (err) return <main className="page"><div className="banner error">{err}</div></main>
  if (!b) return <main className="page"><p>Loading benchmark…</p></main>

  const sev = b.severities
  const methods = Object.keys(b.methods)
  const ab = Object.entries(b.ablation).map(([k, v]) => ({ label: k, value: +(sev.reduce((s, x) => s + v[x], 0) / sev.length).toFixed(1) }))
  const c = b.checks

  return (
    <main className="page">
      <div className="page-head">
        <div>
          <h2>Benchmark on synthetic leaves</h2>
          <p className="muted">{b.n_per_severity} generated leaves per damage level ({b.n_per_severity * sev.length} in total), each with a pixel-exact ground-truth text mask.
            Metrics follow the DIBCO document-binarisation competitions.</p>
        </div>
      </div>

      <div className="metrics">
        <div className="metric"><span>Skew error</span><b>{c.skew_error_deg_mean}°</b></div>
        <div className="metric"><span>Crack IoU</span><b>{c.crack_iou_mean}</b></div>
        <div className="metric"><span>Vein detection</span><b>{Math.round(c.vein_detect_rate * 100)}%</b></div>
        <div className="metric"><span>Vein period error</span><b>{c.vein_period_error_px} px</b></div>
        <div className="metric"><span>Line count accuracy</span><b>{Math.round(c.line_count_accuracy * 100)}%</b></div>
        <div className="metric"><span>Runtime / leaf</span><b>{c.runtime_s_mean} s</b></div>
      </div>

      <div className="grid2">
        <div className="card">
          <h3>F-measure · raw grey image</h3>
          <GroupedBars series={sev} colors={COLORS}
            groups={methods.map((m) => ({ label: m, values: sev.map((s) => b.methods[m][s].raw['F-measure']) }))} />
        </div>
        <div className="card">
          <h3>F-measure · after OlaLeaf pre-processing</h3>
          <GroupedBars series={sev} colors={COLORS}
            groups={methods.map((m) => ({ label: m, values: sev.map((s) => b.methods[m][s].pipeline['F-measure']) }))} />
        </div>
      </div>

      <div className="card">
        <h3>Full results table</h3>
        <div className="table-wrap">
          <table>
            <thead>
              <tr><th rowSpan="2">Method</th>{sev.map((s) => <th key={s} colSpan="3">{s}</th>)}</tr>
              <tr>{sev.map((s) => <React.Fragment key={s}><th>F raw</th><th>F OlaLeaf</th><th>DRD</th></React.Fragment>)}</tr>
            </thead>
            <tbody>
              {methods.map((m) => (
                <tr key={m}>
                  <td><b>{m}</b></td>
                  {sev.map((s) => {
                    const raw = b.methods[m][s].raw['F-measure'], p = b.methods[m][s].pipeline['F-measure']
                    return (
                      <React.Fragment key={s}>
                        <td>{raw.toFixed(1)}</td>
                        <td className={p > raw ? 'up' : 'down'}>{p.toFixed(1)}</td>
                        <td>{b.methods[m][s].pipeline.DRD.toFixed(2)}</td>
                      </React.Fragment>
                    )
                  })}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      <div className="grid2">
        <div className="card">
          <h3>Ablation study (mean F-measure)</h3>
          <Bars items={ab} max={100} unit="%" highlight="Full pipeline" />
          <p className="legend">Each row removes (–) or adds (+) one stage. Bigger drop = more important stage.</p>
        </div>
        <div className="card">
          <h3>Text separability per stage</h3>
          <table>
            <thead><tr><th>Stage</th>{sev.map((s) => <th key={s}>{s}</th>)}</tr></thead>
            <tbody>
              {Object.keys(b.stage_contrast[sev[0]]).map((k) => (
                <tr key={k}><td>{k}</td>{sev.map((s) => <td key={s}>{b.stage_contrast[s][k].toFixed(2)}</td>)}</tr>
              ))}
            </tbody>
          </table>
          <p className="legend">Fisher ratio between ink and leaf pixels — it rises at every stage.</p>
        </div>
      </div>
    </main>
  )
}
