import { existsSync, readFileSync } from 'node:fs'
import { join } from 'node:path'
import { ctcTokens, type BurmeseToken } from './burmese'
import type { BurmeseAnswer } from './burmeseWorker'

/** the Burmese models the build bundles: the main one, and its fine-tune on OpenSLR-80 (for "Transcribe again with") */
export type BurmeseVariant = 'main' | 'openslr80' | 'raj' | 'nara'

/** the files the build bundles (scripts/burmese-model.mjs): resources/burmese next to the app's other resources, the OpenSLR-80 one in openslr80/ */
export function burmeseModelDir(variant: BurmeseVariant = 'main'): string | undefined {
  const sub = variant === 'main' ? [] : [variant]
  const candidates = [
    process.resourcesPath && join(process.resourcesPath, 'burmese', ...sub),
    join(__dirname, '../../resources/burmese', ...sub),
    join(__dirname, '../../../resources/burmese', ...sub),
  ].filter((x): x is string => !!x)
  return candidates.find((d) => existsSync(join(d, 'myanmar_asr.onnx')) && existsSync(join(d, 'tokens.json')))
}

/** what the main process needs of Electron's utility process (tests stand in for it) */
export type Proc = {
  postMessage(m: unknown): void
  on(event: 'message', fn: (m: BurmeseAnswer) => void): unknown
  on(event: 'exit', fn: (code: number) => void): unknown
  kill(): boolean
}
export type Fork = (workerPath: string, args: string[]) => Proc

/** loading the 78 MB model takes about a second; this long and the process is taken to be stuck */
const LOAD_TIMEOUT_MS = 60_000

export type BurmeseRecognizer = {
  /** the syllables in 16 kHz mono samples, with seconds into them */
  read(samples: Float32Array, timeoutMs?: number): Promise<BurmeseToken[]>
  /** Raj (asr/rajProcess.ts) answers with text, no timings: read is then not used */
  readText?(samples: Float32Array, timeoutMs?: number): Promise<string>
  /** the process is let go (after the last meeting, and on quit); the next read starts it again */
  stop(): void
}

/**
 * The Burmese model, started the first time something is read and kept while meetings need it. A process that dies
 * or fails to load fails the reads it had; the next read starts a new one (the transcriber decides when whisper takes
 * over for good).
 */
export function createBurmeseRecognizer(o: { workerPath: string; modelDir: string; fork: Fork }): BurmeseRecognizer {
  const vocab: string[] = JSON.parse(readFileSync(join(o.modelDir, 'tokens.json'), 'utf8'))
  let proc: Proc | null = null
  let ready: Promise<void> | null = null
  let next = 1
  const waiting = new Map<number, { resolve: (ids: Int32Array) => void; reject: (e: Error) => void }>()
  const failAll = (e: Error) => { for (const w of waiting.values()) w.reject(e); waiting.clear() }

  const start = (): Promise<void> => {
    if (ready) return ready
    const p = o.fork(o.workerPath, [join(o.modelDir, 'myanmar_asr.onnx')])
    proc = p
    ready = new Promise<void>((resolve, reject) => {
      const timer = setTimeout(() => { reject(new Error('the Burmese model did not load in time')); drop(p) }, LOAD_TIMEOUT_MS)
      p.on('message', (m) => {
        if ('ready' in m) { clearTimeout(timer); console.info('ASR: the Burmese model is loaded'); resolve(); return }
        if ('failed' in m) { clearTimeout(timer); reject(new Error(`the Burmese model could not load: ${m.failed}`)); drop(p); return }
        const w = waiting.get(m.id)
        if (!w) return
        waiting.delete(m.id)
        if ('error' in m) w.reject(new Error(`the Burmese model failed: ${m.error}`))
        else w.resolve(m.ids)
      })
      p.on('exit', (code) => {
        clearTimeout(timer)
        reject(new Error(`the Burmese model's process ended (${code})`))
        if (proc === p) { proc = null; ready = null; failAll(new Error(`the Burmese model's process ended (${code})`)) }
      })
    })
    // nobody may be waiting on it yet: a failed load is told through the reads
    ready.catch(() => {})
    return ready
  }
  const drop = (p: Proc) => {
    if (proc !== p) return
    proc = null
    ready = null
    try { p.kill() } catch { /* already gone */ }
    failAll(new Error('the Burmese model was stopped'))
  }

  return {
    async read(samples, timeoutMs = 30_000) {
      await start()
      const p = proc!
      const id = next++
      const ids = await new Promise<Int32Array>((resolve, reject) => {
        const timer = setTimeout(() => { waiting.delete(id); reject(new Error('the Burmese model took too long')); drop(p) }, timeoutMs)
        waiting.set(id, { resolve: (v) => { clearTimeout(timer); resolve(v) }, reject: (e) => { clearTimeout(timer); reject(e) } })
        // a copy: the chunk's own samples stay with the pipeline
        p.postMessage({ id, samples: new Float32Array(samples) })
      })
      return ctcTokens(ids, vocab)
    },
    stop() { if (proc) drop(proc) },
  }
}
