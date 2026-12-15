import { createHash } from 'node:crypto'
import { createWriteStream, existsSync, mkdirSync, readFileSync, renameSync, rmSync, statSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'
import { Readable } from 'node:stream'
import { pipeline } from 'node:stream/promises'
import type { SpeechModelResult, SpeechModelRow } from '../shared/speechModels'
import type { BurmeseVariant } from './asr/burmeseProcess'
import { unpackPortable } from './zip'

/**
 * Meet Note: the Burmese speech models, downloaded on request (Settings → Models) into their own folder, each file
 * checked against its sha256. Nothing ships in the installer.
 */
/** unzip: a zip unpacked into the model's folder once checked (the zip goes); the file named must be there after */
export type SpeechFile = { name: string; url: string; sha256: string; bytes: number; unzip?: string }
export type SpeechModel = { id: string; variant: BurmeseVariant; name: string; purpose: string; files: SpeechFile[] }

/** where the converted models are published: this repository's releases (burmese/export_onnx.py made them; .github/workflows/burmese-model.yml) */
export const MODEL_BASE = 'https://github.com/mio-X/meet-note/releases/download'
/** Raj from Hugging Face, pinned to a revision; llama.cpp's llama-server to run it from this repository's raj-runtime-v3 release (.github/workflows/burmese-raj-runtime.yml) */
const RAJ_BASE = 'https://huggingface.co/aungzaythant/Raj-1.7B/resolve/7dbed379408543ec4b88b6a28f2435422b83c5fe/gguf'
const RAJ_RUNTIME_SHA256 = 'a8952f5a7fb4fe50805aed7929d698b99ee8eddef207d059c811be560d9d636d', RAJ_RUNTIME_BYTES = 16082976
const RAJ_MODEL_SHA256 = '7888844eb4b5f7a7d6123d07255cf93b6f35671abd2d4da13a557fc125ffd180', RAJ_MMPROJ_SHA256 = '1345a70dda8fc0b4d7984961d6c5ad868d7d47cf91d3f7f963b30f218fbf16ba'
const TOKENS = { name: 'tokens.json', sha256: '515e83f71ce55ec8a02cfbfbff53902131e958db60c443fa459227f0c0801253', bytes: 41569 }
export const SPEECH_MODELS: SpeechModel[] = [
  { id: 'myanmar-asr', variant: 'main', name: 'Myanmar ASR (Burmese)', purpose: 'Transcribes Burmese when Burmese is the spoken language. Recommended.',
    files: [
      { name: 'myanmar_asr.onnx', url: `${MODEL_BASE}/burmese-model-v1/myanmar_asr.onnx`, sha256: '0014121510b5c88ccce57598075f2902f21b7a75b7bde89f1a7c1cc02275300e', bytes: 78113646 },
      { ...TOKENS, url: `${MODEL_BASE}/burmese-model-v1/tokens.json` },
    ] },
  { id: 'myanmar-asr-openslr80', variant: 'openslr80', name: 'Myanmar ASR, OpenSLR-80 (Burmese)', purpose: 'The same model tuned on Google’s OpenSLR-80 read speech. Pick it in Re-transcribe to compare.',
    files: [
      { name: 'myanmar_asr.onnx', url: `${MODEL_BASE}/burmese-model-openslr80-v1/myanmar_asr.onnx`, sha256: '083607306d0eb0cdb8b08bbd8e4ac9f2a1666ea7fc1a84f53dab439e3f57af03', bytes: 78113646 },
      { ...TOKENS, url: `${MODEL_BASE}/burmese-model-openslr80-v1/tokens.json` },
    ] },
  { id: 'nara-sar', variant: 'nara', name: 'Nara SAR (Burmese and English)', purpose: 'YeeNyunn/nara-sar: spaces between words, numbers as digits, mixed English. Fast enough for any meeting. Pick it in Re-transcribe.',
    files: [
      { name: 'acoustic.onnx', url: `${MODEL_BASE}/nara-sar-v1/acoustic.onnx`, sha256: 'f16c6e4bc3274699004bef99af18bb4be08add6ec7d8b0a036fa48210cdab058', bytes: 365906429 },
      { name: 'language.lm', url: `${MODEL_BASE}/nara-sar-v1/language.lm`, sha256: 'a3d35159009285b32973acbfea40ebc1dd03df71032b83119217f255d4ce3558', bytes: 83704940 },
      { name: 'sar.json', url: `${MODEL_BASE}/nara-sar-v1/sar.json`, sha256: '2ccd3f72f3db378ec2a2749d99ed8e28e532a356d8ed0ab634c2962f75852571', bytes: 185781 },
      { name: 'NOTICE', url: `${MODEL_BASE}/nara-sar-v1/NOTICE`, sha256: '5608e30fea7207e29fdf6f5b8c9d071f74593fe8410af85df19af67597a12fb6', bytes: 1236 },
    ] },
  { id: 'raj-1.7b', variant: 'raj', name: 'Raj 1.7B (Burmese and English)', purpose: 'aungzaythant/Raj-1.7B: punctuation, numbers as digits, English words in English. Slow: for Re-transcribe after a meeting, not live.',
    files: [
      { name: 'raj-runtime-windows-x64.zip', url: `${MODEL_BASE}/raj-runtime-v3/raj-runtime-windows-x64.zip`, sha256: RAJ_RUNTIME_SHA256, bytes: RAJ_RUNTIME_BYTES, unzip: 'raj-runtime/llama-server.exe' },
      { name: 'Raj-1.7B-Q8_0.gguf', url: `${RAJ_BASE}/Raj-1.7B-Q8_0.gguf`, sha256: RAJ_MODEL_SHA256, bytes: 1834422144 },
      { name: 'mmproj-Raj-1.7B-Q8_0.gguf', url: `${RAJ_BASE}/mmproj-Raj-1.7B-Q8_0.gguf`, sha256: RAJ_MMPROJ_SHA256, bytes: 348336480 },
    ] },
]

type Fetch = (url: string, init?: { signal?: AbortSignal }) => Promise<Response>

export function createSpeechModels(o: { root: string; models?: SpeechModel[]; fetch?: Fetch; changed?: () => void; release?: (variant: BurmeseVariant) => void }) {
  const MODELS = o.models ?? SPEECH_MODELS
  const fetchFn = o.fetch ?? ((url, init) => fetch(url, init))
  const jobs = new Map<string, { got: number; total: number; abort: AbortController }>()
  const errors = new Map<string, string>()
  const dirOf = (m: SpeechModel) => join(o.root, m.id)
  const ok = (m: SpeechModel, f: SpeechFile) => {
    const p = join(dirOf(m), f.name)
    try { return existsSync(f.unzip ? join(dirOf(m), f.unzip) : p) && readFileSync(`${p}.ok`, 'utf8') === f.sha256 } catch { return false }
  }
  const ready = (m: SpeechModel) => m.files.every((f) => ok(m, f))
  const find = (id: unknown) => MODELS.find((m) => m.id === id)

  async function download(m: SpeechModel) {
    const job = { got: 0, total: m.files.reduce((n, f) => n + f.bytes, 0), abort: new AbortController() }
    jobs.set(m.id, job); errors.delete(m.id); o.changed?.()
    try {
      mkdirSync(dirOf(m), { recursive: true })
      for (const f of m.files) {
        const path = join(dirOf(m), f.name)
        if (ok(m, f)) { job.got += f.bytes; continue }
        const res = await fetchFn(f.url, { signal: job.abort.signal })
        if (!res.ok || !res.body) throw new Error(`${f.name}: the server answered ${res.status}`)
        const hash = createHash('sha256'), part = `${path}.part`
        const body = Readable.fromWeb(res.body as import('node:stream/web').ReadableStream)
        body.on('data', (chunk: Buffer) => { hash.update(chunk); job.got += chunk.length })
        await pipeline(body, createWriteStream(part))
        if (hash.digest('hex') !== f.sha256) { rmSync(part, { force: true }); throw new Error(`${f.name} arrived damaged (checksum)`) }
        rmSync(`${path}.ok`, { force: true })
        renameSync(part, path)
        if (f.unzip) {
          rmSync(join(dirOf(m), f.unzip.split('/')[0]), { recursive: true, force: true })
          await unpackPortable(path, dirOf(m))
          rmSync(path, { force: true })
        }
        writeFileSync(`${path}.ok`, f.sha256)
      }
    } catch (e) {
      if (!job.abort.signal.aborted) { errors.set(m.id, e instanceof Error ? e.message : String(e)); console.warn('speech model download failed', m.id, e) }
    } finally { jobs.delete(m.id); o.changed?.() }
  }

  return {
    list(): SpeechModelRow[] {
      return MODELS.map((m) => {
        const job = jobs.get(m.id)
        let bytes = 0
        for (const f of m.files) { try { bytes += f.unzip ? f.bytes : statSync(join(dirOf(m), f.name)).size } catch { /* not there */ } }
        const row = { id: m.id, name: m.name, purpose: m.purpose }
        if (job) return { ...row, bytes: job.total, state: 'downloading' as const, fraction: job.total ? Math.min(1, job.got / job.total) : 0 }
        if (ready(m)) return { ...row, bytes, state: 'ready' as const }
        const error = errors.get(m.id)
        return { ...row, bytes: m.files.reduce((n, f) => n + f.bytes, 0), state: error ? 'failed' as const : 'missing' as const, ...(error ? { error } : {}) }
      })
    },
    download(id: unknown): SpeechModelResult {
      const m = find(id)
      if (!m) return 'missing'
      if (jobs.has(m.id)) return 'busy'
      void download(m)
      return 'started'
    },
    remove(id: unknown): SpeechModelResult {
      const m = find(id)
      if (!m) return 'missing'
      jobs.get(m.id)?.abort.abort()
      // the model's process lets go of the file first (Windows can't delete a file that is open)
      o.release?.(m.variant)
      try { rmSync(dirOf(m), { recursive: true, force: true, maxRetries: 5, retryDelay: 200 }); errors.delete(m.id); o.changed?.(); return 'removed' } catch (e) { console.warn('could not remove a speech model', e); return 'failed' }
    },
    /** the folder with a downloaded model's files, when it is all there and checked */
    dir(variant: BurmeseVariant): string | undefined {
      const m = MODELS.find((x) => x.variant === variant)
      return m && ready(m) ? dirOf(m) : undefined
    },
  }
}
