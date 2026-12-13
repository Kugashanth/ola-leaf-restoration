import React, { useState } from 'react'

const HELP = {
  method: 'How ink is separated from leaf. Sauvola adapts the threshold to each local window.',
  window: 'Size of the local window (px) for local thresholds. ~1–2× the character height.',
  k: 'Sensitivity of the local threshold. Higher k → fewer ink pixels.',
  gamma: 'Power-law s = r^γ. γ > 1 darkens faded ink.',
  clahe_clip: 'CLAHE contrast limit. 0 = off. Helps the eye, but also boosts fibre noise.',
  denoise: 'Noise filter applied after illumination correction.',
  fibre_mode: 'Fourier filtering of the periodic leaf veins.',
  inpaint: 'How detected cracks are filled in.',
  bg_size: 'Disc size for background estimation. Must be bigger than the stroke width.',
  channel: 'Which colour channel to analyse.',
}

function Slider({ name, label, min, max, step, value, onChange }) {
  return (
    <label className="field" title={HELP[name]}>
      <span>{label}<b>{value ?? '—'}</b></span>
      <input type="range" min={min} max={max} step={step} value={value ?? min}
        onChange={(e) => onChange(name, Number(e.target.value))} />
    </label>
  )
}

function Select({ name, label, options, value, onChange }) {
  return (
    <label className="field" title={HELP[name]}>
      <span>{label}</span>
      <select value={value} onChange={(e) => onChange(name, e.target.value)}>
        {options.map((o) => <option key={o} value={o}>{o}</option>)}
      </select>
    </label>
  )
}

function Toggle({ name, label, value, onChange }) {
  return (
    <label className="toggle">
      <input type="checkbox" checked={!!value} onChange={(e) => onChange(name, e.target.checked)} />
      <span>{label}</span>
    </label>
  )
}

export default function ParamsPanel({ params, setParams, defaults, choices, onRun, loading }) {
  const [open, setOpen] = useState(false)
  const set = (k, v) => setParams((p) => ({ ...p, [k]: v }))
  return (
    <div className="panel">
      <h3>2 · Tune the pipeline</h3>
      <Select name="method" label="Binarisation" options={choices.method || []} value={params.method} onChange={set} />
      <Slider name="window" label="Window" min={11} max={101} step={2} value={params.window} onChange={set} />
      <Slider name="k" label="k" min={0.05} max={0.6} step={0.05} value={params.k} onChange={set} />
      <Slider name="gamma" label="Gamma γ" min={0.5} max={2.5} step={0.1} value={params.gamma} onChange={set} />
      <Slider name="clahe_clip" label="CLAHE clip" min={0} max={4} step={0.5} value={params.clahe_clip} onChange={set} />

      <button className="link" onClick={() => setOpen(!open)}>{open ? '▾' : '▸'} Advanced</button>
      {open && (
        <div className="adv">
          <Select name="denoise" label="Denoise" options={choices.denoise || []} value={params.denoise} onChange={set} />
          <Select name="fibre_mode" label="Fibre removal (FFT)" options={choices.fibre_mode || []} value={params.fibre_mode} onChange={set} />
          <Select name="inpaint" label="Crack inpainting" options={choices.inpaint || []} value={params.inpaint} onChange={set} />
          <Select name="channel" label="Channel" options={choices.channel || []} value={params.channel} onChange={set} />
          <Slider name="bg_size" label="Background disc" min={7} max={61} step={2} value={params.bg_size} onChange={set} />
          <Toggle name="illumination" label="Illumination / stain correction" value={params.illumination} onChange={set} />
          <Toggle name="detect_cracks" label="Detect cracks" value={params.detect_cracks} onChange={set} />
        </div>
      )}
      <div className="row2">
        <button className="primary" onClick={onRun} disabled={loading}>{loading ? 'Restoring…' : 'Restore leaf'}</button>
        <button className="ghost" onClick={() => setParams(defaults)} disabled={loading}>Reset</button>
      </div>
    </div>
  )
}
