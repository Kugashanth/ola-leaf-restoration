import React, { useState } from 'react'
import { api } from '../api.js'

export default function ComparePage({ source, params }) {
  const [data, setData] = useState(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')

  const go = async () => {
    setLoading(true); setError('')
    try { setData(await api.run('compare', { file: source.file, sampleId: source.id, params })) }
    catch (e) { setError(e.message) } finally { setLoading(false) }
  }

  return (
    <main className="page">
      <div className="page-head">
        <div>
          <h2>Compare binarisation methods</h2>
          <p className="muted">Every method is run twice on <b>{source?.title || '—'}</b>: on the raw grey leaf and on the OlaLeaf-enhanced leaf.
            Choose another leaf on the Restore tab.</p>
        </div>
        <button className="primary" onClick={go} disabled={loading || !source}>{loading ? 'Running…' : 'Run comparison'}</button>
      </div>
      {error && <div className="banner error">{error}</div>}
      {data && (
        <div className="compare">
          {data.results.map((r) => (
            <div className="card" key={r.method}>
              <h3 className="method">{r.method}</h3>
              {['raw', 'pipeline'].map((k) => (
                <div key={k} className="cmp-row">
                  <div className="cmp-label">
                    <b>{k === 'raw' ? 'Raw grey' : 'After OlaLeaf'}</b>
                    {r[k].metrics && <span>F {r[k].metrics['F-measure']}% · DRD {r[k].metrics.DRD}</span>}
                  </div>
                  <img src={r[k].image} alt={`${r.method} ${k}`} />
                </div>
              ))}
            </div>
          ))}
        </div>
      )}
    </main>
  )
}
