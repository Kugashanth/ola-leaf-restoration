import React, { useEffect, useState } from 'react'
import { api } from './api.js'
import SourcePicker from './components/SourcePicker.jsx'
import ParamsPanel from './components/ParamsPanel.jsx'
import ResultView from './components/ResultView.jsx'
import ComparePage from './components/ComparePage.jsx'
import BenchmarkPage from './components/BenchmarkPage.jsx'
import TheoryPage from './components/TheoryPage.jsx'

const TABS = [
  { id: 'restore', label: 'Restore' },
  { id: 'compare', label: 'Compare methods' },
  { id: 'benchmark', label: 'Benchmark' },
  { id: 'theory', label: 'How it works' },
]

export default function App() {
  const [tab, setTab] = useState('restore')
  const [samples, setSamples] = useState([])
  const [defaults, setDefaults] = useState(null)
  const [choices, setChoices] = useState({})
  const [params, setParams] = useState(null)
  const [source, setSource] = useState(null)
  const [result, setResult] = useState(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const [online, setOnline] = useState(true)

  useEffect(() => {
    api.samples().then((s) => {
      setSamples(s)
      if (s.length) setSource({ type: 'sample', id: s[2]?.id || s[0].id, title: (s[2] || s[0]).title, preview: api.url((s[2] || s[0]).url), hasGt: true })
    }).catch(() => setOnline(false))
    api.params().then((p) => { setDefaults(p.defaults); setParams(p.defaults); setChoices(p.choices) }).catch(() => {})
  }, [])

  const run = async () => {
    if (!source) return
    setLoading(true); setError('')
    try {
      const res = await api.run('process', { file: source.file, sampleId: source.id, params })
      setResult(res)
    } catch (e) { setError(e.message) } finally { setLoading(false) }
  }

  // auto-run when a new source is chosen
  useEffect(() => { if (source && params && tab === 'restore') run() }, [source])  // eslint-disable-line

  return (
    <div className="app">
      <header className="topbar">
        <div className="brand">
          <img src="/leaf.svg" alt="" />
          <div>
            <h1>OlaLeaf</h1>
            <p>Palm-leaf manuscript restoration <span className="si">පුස්කොළ පොත්</span></p>
          </div>
        </div>
        <nav>
          {TABS.map((t) => (
            <button key={t.id} className={tab === t.id ? 'active' : ''} onClick={() => setTab(t.id)}>{t.label}</button>
          ))}
        </nav>
      </header>

      {!online && <div className="banner error">Cannot reach the API. Start the backend: <code>uvicorn app.main:app --reload</code> in <code>backend/</code>.</div>}

      {tab === 'restore' && (
        <main className="restore">
          <aside className="sidebar">
            <SourcePicker samples={samples} source={source} setSource={setSource} />
            {params && (
              <ParamsPanel params={params} setParams={setParams} defaults={defaults} choices={choices}
                onRun={run} loading={loading} />
            )}
          </aside>
          <section className="content">
            {error && <div className="banner error">{error}</div>}
            <ResultView result={result} loading={loading} source={source} />
          </section>
        </main>
      )}
      {tab === 'compare' && <ComparePage source={source} params={params} />}
      {tab === 'benchmark' && <BenchmarkPage />}
      {tab === 'theory' && <TheoryPage />}

      <footer>
        DS5107 Image Processing · Individual Project · T. Kugashanth (22CDS0446) · Sabaragamuwa University of Sri Lanka
      </footer>
    </div>
  )
}
