import React, { useRef, useState } from 'react'
import { api } from '../api.js'

export default function SourcePicker({ samples, source, setSource }) {
  const inputRef = useRef(null)
  const [drag, setDrag] = useState(false)
  const [busy, setBusy] = useState('')

  const pickFile = (file) => {
    if (!file || !file.type.startsWith('image/')) return
    setSource({ type: 'file', file, title: file.name, preview: URL.createObjectURL(file), hasGt: false })
  }

  const gen = async (sev) => {
    setBusy(sev)
    try {
      const g = await api.generate(sev)
      setSource({ type: 'generated', id: g.id, title: g.title, preview: g.image, hasGt: true })
    } finally { setBusy('') }
  }

  return (
    <div className="panel">
      <h3>1 · Choose a leaf</h3>
      <div
        className={`drop ${drag ? 'drag' : ''}`}
        onClick={() => inputRef.current.click()}
        onDragOver={(e) => { e.preventDefault(); setDrag(true) }}
        onDragLeave={() => setDrag(false)}
        onDrop={(e) => { e.preventDefault(); setDrag(false); pickFile(e.dataTransfer.files[0]) }}
      >
        <strong>Upload your own photo</strong>
        <span>drop an image here or click · JPG / PNG</span>
        <input ref={inputRef} type="file" accept="image/*" hidden onChange={(e) => pickFile(e.target.files[0])} />
      </div>

      <div className="label">Sample leaves (with ground truth)</div>
      <div className="samples">
        {samples.map((s) => (
          <button key={s.id} className={`sample ${source?.id === s.id ? 'on' : ''}`}
            onClick={() => setSource({ type: 'sample', id: s.id, title: s.title, preview: api.url(s.url), hasGt: true })}>
            <img src={api.url(s.url)} alt={s.title} loading="lazy" />
            <span className={`sev ${s.severity}`}>{s.severity}</span>
          </button>
        ))}
      </div>

      <div className="label">Generate a new damaged leaf</div>
      <div className="row3">
        {['light', 'medium', 'heavy'].map((s) => (
          <button key={s} className={`ghost sev-btn ${s}`} disabled={!!busy} onClick={() => gen(s)}>
            {busy === s ? '…' : s}
          </button>
        ))}
      </div>
    </div>
  )
}
