import React, { useEffect, useMemo, useState } from 'react'
import { Histogram, Profile, Bars } from './Charts.jsx'

function BeforeAfter({ before, after, labels = ['Before', 'After'] }) {
  const [pos, setPos] = useState(50)
  return (
    <div className="ba">
      <img src={before} alt="before" />
      <div className="ba-after" style={{ clipPath: `inset(0 0 0 ${pos}%)` }}><img src={after} alt="after" /></div>
      <div className="ba-line" style={{ left: `${pos}%` }} />
      <span className="ba-tag l">{labels[0]}</span><span className="ba-tag r">{labels[1]}</span>
      <input type="range" min="0" max="100" value={pos} onChange={(e) => setPos(Number(e.target.value))} aria-label="compare" />
    </div>
  )
}

function Metric({ label, value, hint, good }) {
  return (
    <div className={`metric ${good ? 'good' : ''}`} title={hint}>
      <span>{label}</span><b>{value}</b>
    </div>
  )
}

function download(dataUrl, name) {
  const a = document.createElement('a'); a.href = dataUrl; a.download = name; a.click()
}

export default function ResultView({ result, loading, source }) {
  const [active, setActive] = useState('reading')
  const [afterKey, setAfterKey] = useState('reading')
  useEffect(() => { if (result) setActive('reading') }, [result])
  const byKey = useMemo(() => Object.fromEntries((result?.stages || []).map((s) => [s.key, s])), [result])

  if (!result) {
    return (
      <div className="empty">
        {source?.preview && <img src={source.preview} alt="" />}
        <p>{loading ? 'Restoring the leaf…' : 'Choose a leaf on the left and press “Restore leaf”.'}</p>
      </div>
    )
  }
  const st = byKey[active]
  const m = result.metrics || {}
  const contrast = byKey.contrast?.extra || {}

  return (
    <div className={`result ${loading ? 'dim' : ''}`}>
      <div className="result-head">
        <div>
          <h2>{result.name}</h2>
          <p className="muted">Skew {result.info.skew_deg}° · {result.info.fibre_peaks} fibre peaks removed · {result.total_ms} ms</p>
        </div>
        <div className="row2">
          <button className="ghost" onClick={() => download(byKey.reading.image, 'olaleaf_reading_view.jpg')}>⬇ Reading view</button>
          <button className="ghost" onClick={() => download(byKey.binary.image, 'olaleaf_binary.png')}>⬇ Binary</button>
        </div>
      </div>

      <div className="metrics">
        {result.has_gt ? (
          <>
            <Metric label="F-measure" value={`${m['F-measure']}%`} hint="Harmonic mean of precision & recall of ink pixels" good />
            <Metric label="Precision" value={`${m.Precision}%`} />
            <Metric label="Recall" value={`${m.Recall}%`} />
            <Metric label="PSNR" value={`${m.PSNR} dB`} />
            <Metric label="DRD" value={m.DRD} hint="Distance Reciprocal Distortion – lower is better" />
          </>
        ) : <Metric label="Ground truth" value="none (uploaded photo)" />}
        <Metric label="Lines" value={result.layout.n_lines} />
        <Metric label="Words" value={result.layout.n_words} />
        <Metric label="Glyphs" value={result.layout.n_glyphs} />
      </div>

      <div className="card">
        <div className="card-head">
          <h3>Before / after</h3>
          <div className="seg">
            {[['reading', 'Reading view'], ['colour', 'Colour'], ['binary', 'Binary']].map(([k, l]) => (
              <button key={k} className={afterKey === k ? 'on' : ''} onClick={() => setAfterKey(k)}>{l}</button>
            ))}
          </div>
        </div>
        <BeforeAfter before={byKey.deskew.image} after={byKey[afterKey].image} labels={['Deskewed photo', byKey[afterKey].title]} />
      </div>

      <div className="card">
        <h3>Pipeline stages <span className="muted">— click a stage</span></h3>
        <div className="strip">
          {result.stages.map((s, i) => (
            <button key={s.key} className={`thumb ${active === s.key ? 'on' : ''}`} onClick={() => setActive(s.key)}>
              <img src={s.image} alt={s.title} />
              <span><i>{i + 1}</i>{s.title}</span>
            </button>
          ))}
        </div>
        {st && (
          <div className="stage">
            <img src={st.image} alt={st.title} />
            <div className="stage-text">
              <h4>{st.title}</h4>
              <span className="tag">{st.lecture}</span>
              <p>{st.description}</p>
            </div>
          </div>
        )}
      </div>

      <div className="grid2">
        <div className="card">
          <h3>Grey-level histogram</h3>
          <Histogram before={contrast.hist_before} after={contrast.hist_after} />
          <p className="legend"><i className="sw brown" /> original grey <i className="sw blue" /> after enhancement</p>
        </div>
        <div className="card">
          <h3>Horizontal projection profile</h3>
          <Profile profile={result.layout.profile} lines={result.layout.lines} />
          <p className="legend">Ink pixels per row. Shaded bands = detected text lines.</p>
        </div>
      </div>

      <div className="grid2">
        <div className="card">
          <h3>Stage timings (ms)</h3>
          <Bars items={Object.entries(result.timings_ms).map(([k, v]) => ({ label: k, value: v }))} />
        </div>
        {m.stage_contrast && (
          <div className="card">
            <h3>Ink / leaf separability after each stage</h3>
            <Bars items={Object.entries(m.stage_contrast).map(([k, v]) => ({ label: k, value: v }))} color="#c98b2b" />
            <p className="legend">Fisher ratio |μ<sub>leaf</sub> − μ<sub>ink</sub>| / √(σ²<sub>leaf</sub> + σ²<sub>ink</sub>) measured with the ground truth.</p>
          </div>
        )}
      </div>
    </div>
  )
}
