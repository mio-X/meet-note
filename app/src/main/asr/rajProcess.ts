import { spawn as nodeSpawn, type ChildProcess } from 'node:child_process'
import { createServer } from 'node:net'
import { cpus } from 'node:os'
import { join } from 'node:path'
import type { BurmeseRecognizer } from './burmeseProcess'

/**
 * Meet Note: Raj 1.7B (aungzaythant/Raj-1.7B, Qwen3-ASR for Burmese with English mixed in) in llama.cpp's
 * llama-server, both downloaded in Settings → Models. The server starts on the first read and stays until stop();
 * each read sends one stretch of audio as a WAV and gets the text back, without timings.
 */
export type Spawn = (exe: string, args: string[]) => Pick<ChildProcess, 'kill' | 'on' | 'stderr'>
type Fetch = (url: string, init?: RequestInit) => Promise<Response>

/** loading 2 GB, on a slow disk too */
const LOAD_TIMEOUT_MS = 180_000
const THREADS = Math.max(1, Math.min(8, Math.floor(cpus().length / 2)))

/** 16 kHz mono samples as a 16-bit WAV file */
export function wav(samples: Float32Array): Buffer {
  const out = Buffer.alloc(44 + samples.length * 2)
  out.write('RIFF', 0); out.writeUInt32LE(36 + samples.length * 2, 4); out.write('WAVE', 8)
  out.write('fmt ', 12); out.writeUInt32LE(16, 16); out.writeUInt16LE(1, 20); out.writeUInt16LE(1, 22)
  out.writeUInt32LE(16000, 24); out.writeUInt32LE(32000, 28); out.writeUInt16LE(2, 32); out.writeUInt16LE(16, 34)
  out.write('data', 36); out.writeUInt32LE(samples.length * 2, 40)
  for (let i = 0; i < samples.length; i++) out.writeInt16LE(Math.round(Math.max(-1, Math.min(1, samples[i])) * 32767), 44 + i * 2)
  return out
}

/** Qwen3-ASR answers "language Burmese<asr_text>…": the words only */
export function rajText(answer: string): string {
  const at = answer.indexOf('<asr_text>')
  if (at < 0) return /^\s*language\s+\S+\s*$/i.test(answer) ? '' : answer.trim()
  return answer.slice(at + '<asr_text>'.length).replace(/<\/asr_text>[\s\S]*$/, '').trim()
}

const freePort = () => new Promise<number>((resolve, reject) => {
  const srv = createServer().listen(0, '127.0.0.1', () => { const a = srv.address(); srv.close(() => typeof a === 'object' && a ? resolve(a.port) : reject(new Error('no port'))) })
  srv.on('error', reject)
})

export function createRajRecognizer(o: { dir: string; spawn?: Spawn; fetch?: Fetch; port?: () => Promise<number> }): BurmeseRecognizer {
  const spawn: Spawn = o.spawn ?? ((exe, args) => nodeSpawn(exe, args, { windowsHide: true, stdio: ['ignore', 'ignore', 'pipe'] }))
  const fetchFn: Fetch = o.fetch ?? ((url, init) => fetch(url, init))
  let proc: ReturnType<Spawn> | null = null
  let ready: Promise<string> | null = null
  /** the graphics card failed to load it once: the processor only from then on */
  let cpuOnly = false

  const start = (): Promise<string> => {
    if (ready) return ready
    ready = (async () => {
      const port = await (o.port ?? freePort)()
      const args = ['-m', join(o.dir, 'Raj-1.7B-Q8_0.gguf'), '--mmproj', join(o.dir, 'mmproj-Raj-1.7B-Q8_0.gguf'),
        '--host', '127.0.0.1', '--port', String(port), '-c', '8192', '-t', String(THREADS), '-np', '1', ...(cpuOnly ? ['-ngl', '0', '--no-mmproj-offload'] : [])]
      const p = spawn(join(o.dir, 'raj-runtime', 'llama-server.exe'), args)
      proc = p
      let tail = ''
      p.stderr?.on('data', (d: Buffer) => { tail = (tail + d.toString()).slice(-2000) })
      let exited = false
      p.on('exit', (code: number | null) => {
        exited = true
        if (proc === p) { proc = null; ready = null }
        console.warn('ASR: Raj\'s llama-server ended', code, tail.split('\n').slice(-5).join(' | '))
      })
      const url = `http://127.0.0.1:${port}`
      const until = Date.now() + LOAD_TIMEOUT_MS
      while (Date.now() < until) {
        if (exited) {
          if (!cpuOnly) { cpuOnly = true; console.warn('ASR: Raj did not load on the graphics card: the processor reads it'); ready = null; return start() }
          throw new Error(`Raj's llama-server stopped while loading: ${tail.split('\n').slice(-3).join(' ')}`)
        }
        const ok = await fetchFn(`${url}/health`).then((r) => r.ok, () => false)
        if (ok) { console.info('ASR: Raj is loaded'); return url }
        await new Promise((r) => setTimeout(r, 500))
      }
      stop()
      throw new Error('Raj did not load in time')
    })()
    ready.catch(() => {})
    return ready
  }
  const stop = () => { const p = proc; proc = null; ready = null; try { p?.kill() } catch { /* gone */ } }

  return {
    read: async () => { throw new Error('Raj reads text only') },
    async readText(samples, timeoutMs = 300_000) {
      const url = await start()
      const body = { temperature: 0, max_tokens: 2048, messages: [{ role: 'user', content: [
        { type: 'input_audio', input_audio: { data: wav(samples).toString('base64'), format: 'wav' } },
        { type: 'text', text: 'Transcribe the audio.' },
      ] }] }
      const res = await fetchFn(`${url}/v1/chat/completions`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body), signal: AbortSignal.timeout(timeoutMs) })
      if (!res.ok) throw new Error(`Raj answered ${res.status}`)
      const out = await res.json() as { choices?: { message?: { content?: string } }[] }
      return rajText(out.choices?.[0]?.message?.content ?? '')
    },
    stop,
  }
}
