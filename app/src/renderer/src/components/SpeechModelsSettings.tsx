import { useEffect, useState } from 'react'
import type { SpeechModelRow } from '../../../shared/speechModels'
import { modelSize } from './ModelsSettings'

/** Meet Note: the latest list of downloadable speech models, read again every second while shown */
export function useSpeechModels(): SpeechModelRow[] | undefined {
  const [rows, setRows] = useState<SpeechModelRow[]>()
  useEffect(() => {
    let stopped = false, timer: ReturnType<typeof setTimeout>
    const refresh = async () => {
      try { const next = await window.yogurt.speechModels.list(); if (!stopped) setRows(next) } catch { /* tried again */ }
      finally { if (!stopped) timer = setTimeout(() => void refresh(), 1000) }
    }
    void refresh()
    return () => { stopped = true; clearTimeout(timer) }
  }, [])
  return rows
}

/** Meet Note: Burmese speech models with a Download / Remove button each (English only for now) */
export function SpeechModelsSettings() {
  const rows = useSpeechModels()
  if (!rows) return null
  return <section aria-labelledby="speech-models-heading" data-testid="settings-speech-models">
    <div className="settings-models-heading"><h2 id="speech-models-heading" className="settings-section-heading">Burmese speech models</h2></div>
    <div className="settings-group">
      {rows.map((m) => {
        const pct = m.fraction === undefined ? undefined : Math.floor(m.fraction * 100)
        return <div key={m.id} className="settings-row settings-model-row" data-testid={`speech-model-${m.id}`}>
          <div className="settings-row-copy">
            <p className="settings-label settings-model-name" title={m.name}>{m.name}</p>
            <p className="settings-description">{m.purpose}</p>
            <p className="settings-description settings-model-size">{modelSize(m.bytes)} · {m.state === 'ready' ? 'Downloaded' : m.state === 'downloading' ? `Downloading · ${pct}%` : 'Not downloaded'}</p>
            {m.state === 'failed' && <p role="alert" className="settings-description">The download failed: {m.error}</p>}
            {pct !== undefined && <div className="notes-download-progress" role="progressbar" aria-label={m.name} aria-valuemin={0} aria-valuemax={100} aria-valuenow={pct}><span style={{ width: `${pct}%` }} /></div>}
          </div>
          {m.state === 'ready'
            ? <button className="workspace-button settings-action" aria-label={`Remove ${m.name}`} onClick={() => void window.yogurt.speechModels.remove(m.id)}>Remove</button>
            : m.state === 'downloading'
              ? <button className="workspace-button settings-action" aria-label={`Cancel downloading ${m.name}`} onClick={() => void window.yogurt.speechModels.remove(m.id)}>Cancel</button>
              : <button className="workspace-button settings-action" data-testid={`speech-model-download-${m.id}`} aria-label={`Download ${m.name}`} onClick={() => void window.yogurt.speechModels.download(m.id)}>{m.state === 'failed' ? 'Try again' : 'Download'}</button>}
        </div>
      })}
    </div>
  </section>
}
