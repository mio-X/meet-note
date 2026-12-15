import type { BurmeseRecognizer, Fork } from './burmeseProcess'
import type { NaraAnswer } from './naraWorker'

/** loading 366 MB and the 84 MB language model */
const LOAD_TIMEOUT_MS = 120_000

/** Meet Note: Nara SAR in its utility process (naraWorker.ts), started on the first read; text without timings */
export function createNaraRecognizer(o: { workerPath: string; modelDir: string; fork: Fork }): BurmeseRecognizer {
  type P = ReturnType<Fork>
  let proc: P | null = null
  let ready: Promise<void> | null = null
  let next = 1
  const waiting = new Map<number, { resolve: (t: string) => void; reject: (e: Error) => void }>()
  const failAll = (e: Error) => { for (const w of waiting.values()) w.reject(e); waiting.clear() }
  const drop = (p: P) => {
    if (proc !== p) return
    proc = null; ready = null
    try { p.kill() } catch { /* gone */ }
    failAll(new Error('Nara SAR was stopped'))
  }
  const start = (): Promise<void> => {
    if (ready) return ready
    const p = o.fork(o.workerPath, [o.modelDir])
    proc = p
    ready = new Promise<void>((resolve, reject) => {
      const timer = setTimeout(() => { reject(new Error('Nara SAR did not load in time')); drop(p) }, LOAD_TIMEOUT_MS)
      p.on('message', (raw) => {
        const m = raw as unknown as NaraAnswer
        if ('ready' in m) { clearTimeout(timer); console.info('ASR: Nara SAR is loaded'); resolve(); return }
        if ('failed' in m) { clearTimeout(timer); reject(new Error(`Nara SAR could not load: ${m.failed}`)); drop(p); return }
        const w = waiting.get(m.id)
        if (!w) return
        waiting.delete(m.id)
        if ('error' in m) w.reject(new Error(`Nara SAR failed: ${m.error}`))
        else w.resolve(m.text)
      })
      p.on('exit', (code) => {
        clearTimeout(timer)
        reject(new Error(`Nara SAR's process ended (${code})`))
        if (proc === p) { proc = null; ready = null; failAll(new Error(`Nara SAR's process ended (${code})`)) }
      })
    })
    ready.catch(() => {})
    return ready
  }
  return {
    read: async () => { throw new Error('Nara SAR reads text only') },
    async readText(samples, timeoutMs = 120_000) {
      await start()
      const p = proc!
      const id = next++
      return new Promise<string>((resolve, reject) => {
        const timer = setTimeout(() => { waiting.delete(id); reject(new Error('Nara SAR took too long')); drop(p) }, timeoutMs)
        waiting.set(id, { resolve: (v) => { clearTimeout(timer); resolve(v) }, reject: (e) => { clearTimeout(timer); reject(e) } })
        p.postMessage({ id, samples: new Float32Array(samples) })
      })
    },
    stop() { if (proc) drop(proc) },
  }
}
