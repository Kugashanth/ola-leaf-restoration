const BASE = import.meta.env.VITE_API_BASE || ''

async function handle(res) {
  if (!res.ok) {
    let msg = res.statusText
    try { msg = (await res.json()).detail || msg } catch { /* ignore */ }
    throw new Error(msg)
  }
  return res.json()
}

export const api = {
  samples: () => fetch(`${BASE}/api/samples`).then(handle),
  params: () => fetch(`${BASE}/api/params`).then(handle),
  benchmark: () => fetch(`${BASE}/api/benchmark`).then(handle),
  generate: (severity) => {
    const fd = new FormData(); fd.append('severity', severity)
    return fetch(`${BASE}/api/generate`, { method: 'POST', body: fd }).then(handle)
  },
  run: (endpoint, { file, sampleId, params }) => {
    const fd = new FormData()
    if (file) fd.append('file', file)
    else if (sampleId) fd.append('sample_id', sampleId)
    fd.append('params', JSON.stringify(params || {}))
    return fetch(`${BASE}/api/${endpoint}`, { method: 'POST', body: fd }).then(handle)
  },
  url: (p) => `${BASE}${p}`,
}
