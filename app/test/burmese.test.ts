import { mkdtempSync, writeFileSync } from 'node:fs'
import { createServer, type Server } from 'node:http'
import type { AddressInfo } from 'node:net'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, describe, expect, it } from 'vitest'
import { burmeseSegments, ctcTokens, FRAME_S, isBurmese, type BurmeseToken } from '../src/main/asr/burmese'
import { createBurmeseRecognizer, type Proc } from '../src/main/asr/burmeseProcess'
import type { BurmeseAnswer } from '../src/main/asr/burmeseWorker'
import { createBurmeseReader, createTranscriber } from '../src/main/asr/transcribe'
import type { Chunk } from '../src/main/asr/chunker'

const VOCAB = ['<blank>', '<unk>', 'မင်္ဂ', 'လာ', 'ပါ', 'နေ', 'ကောင်း', 'လား']

describe('Burmese, the language', () => {
  it('is known by its code, a locale, or whisper\'s name for it', () => {
    for (const l of ['my', 'my-MM', 'burmese', 'Burmese', 'myanmar']) expect(isBurmese(l)).toBe(true)
    for (const l of ['en', 'th', 'malay', 'ms', '', undefined, null]) expect(isBurmese(l)).toBe(false)
  })
})

describe("the Burmese model's output", () => {
  it('collapses repeats, drops blanks and the unknown token, and keeps each syllable\'s frames as its time', () => {
    const ids = [0, 2, 2, 0, 3, 3, 3, 0, 0, 1, 1, 0, 4, 0, 4]
    const t = ctcTokens(ids, VOCAB)
    expect(t.map((x) => x.text)).toEqual(['မင်္ဂ', 'လာ', 'ပါ', 'ပါ'])
    expect(t[0]).toEqual({ text: 'မင်္ဂ', start: 1 * FRAME_S, end: 3 * FRAME_S })
    expect(t[1].start).toBeCloseTo(4 * FRAME_S)
    expect(t[1].end).toBeCloseTo(7 * FRAME_S)
    // repeats of the unknown token never stretch the syllable before them
    expect(t[1].end).toBeLessThan(9 * FRAME_S)
  })
  it('takes the BigInt ids onnxruntime gives, and skips ids past the vocabulary', () => {
    expect(ctcTokens(BigInt64Array.from([2n, 0n, 99n, 0n, 3n]), VOCAB).map((x) => x.text)).toEqual(['မင်္ဂ', 'လာ'])
  })
  it('writes a phrase without spaces, a space after a pause, and a new line after a long one', () => {
    const at = (text: string, start: number): BurmeseToken => ({ text, start, end: start + 0.1 })
    const segs = burmeseSegments([at('မင်္ဂ', 0), at('လာ', 0.12), at('ပါ', 0.24), at('နေ', 0.8), at('ကောင်း', 0.92), at('လား', 3)])
    expect(segs.map((s) => s.text)).toEqual([' မင်္ဂလာပါ နေကောင်း', ' လား'])
    expect(segs[0].words!.map((w) => w.word)).toEqual([' မင်္ဂလာပါ', ' နေကောင်း'])
    expect(segs[0].start).toBe(0)
    expect(segs[0].end).toBeCloseTo(1.02)
    expect(segs[1].start).toBe(3)
    expect(burmeseSegments([])).toEqual([])
  })
})

/** a stand-in utility process: answers each request with the ids `answer` gives, or as told */
function fakeFork(o: { answer?: (samples: Float32Array) => number[]; load?: 'ok' | 'fail' | 'never'; /** the first process dies on this request */ crashOn?: number } = {}) {
  const forks: string[][] = []
  let killed = 0
  const fork = (_path: string, args: string[]): Proc => {
    forks.push(args)
    const first = forks.length === 1
    const on: { message?: (m: BurmeseAnswer) => void; exit?: (code: number) => void } = {}
    let n = 0, dead = false
    const p: Proc = {
      on: ((event: 'message' | 'exit', fn: never) => { on[event] = fn }) as Proc['on'],
      postMessage: (m) => {
        const { id, samples } = m as { id: number; samples: Float32Array }
        n++
        setTimeout(() => {
          if (dead) return
          if (first && o.crashOn === n) { dead = true; on.exit?.(3); return }
          on.message?.({ id, ids: Int32Array.from(o.answer?.(samples) ?? [2, 3, 4]) })
        }, 1)
      },
      kill: () => { killed++; dead = true; return true },
    }
    setTimeout(() => {
      if (o.load === 'fail') { on.message?.({ failed: 'no such file' }); return }
      if (o.load !== 'never') on.message?.({ ready: true })
    }, 1)
    return p
  }
  return { fork, forks, killed: () => killed }
}
const modelDir = () => { const d = mkdtempSync(join(tmpdir(), 'meetnote-bm-')); writeFileSync(join(d, 'tokens.json'), JSON.stringify(VOCAB)); return d }

describe('the Burmese model process', () => {
  it('starts on the first read with the model beside tokens.json, keeps it, and gives syllables', async () => {
    const f = fakeFork()
    const dir = modelDir()
    const r = createBurmeseRecognizer({ workerPath: '/w.js', modelDir: dir, fork: f.fork })
    expect(f.forks).toHaveLength(0)
    expect((await r.read(new Float32Array(1600))).map((t) => t.text)).toEqual(['မင်္ဂ', 'လာ', 'ပါ'])
    expect((await r.read(new Float32Array(1600))).length).toBe(3)
    expect(f.forks).toEqual([[join(dir, 'myanmar_asr.onnx')]])
  })
  it('fails a read when the model can not load, and tries a new process on the next one', async () => {
    const f = fakeFork({ load: 'fail' })
    const r = createBurmeseRecognizer({ workerPath: '/w.js', modelDir: modelDir(), fork: f.fork })
    await expect(r.read(new Float32Array(10))).rejects.toThrow(/could not load: no such file/)
    await expect(r.read(new Float32Array(10))).rejects.toThrow(/could not load/)
    expect(f.forks).toHaveLength(2)
  })
  it('fails the reads of a process that dies, and starts again after', async () => {
    const f = fakeFork({ crashOn: 1 })
    const r = createBurmeseRecognizer({ workerPath: '/w.js', modelDir: modelDir(), fork: f.fork })
    await expect(r.read(new Float32Array(10))).rejects.toThrow(/process ended \(3\)/)
    expect((await r.read(new Float32Array(10))).length).toBe(3)
    expect(f.forks).toHaveLength(2)
  })
  it('lets a stuck read go and the process with it', async () => {
    const f = fakeFork({ answer: () => [], crashOn: undefined })
    const r = createBurmeseRecognizer({ workerPath: '/w.js', modelDir: modelDir(), fork: (p, a) => { const proc = f.fork(p, a); return { ...proc, postMessage: () => {} } } })
    await expect(r.read(new Float32Array(10), 20)).rejects.toThrow(/took too long/)
    expect(f.killed()).toBe(1)
  })
})

const servers: Server[] = []
afterEach(async () => { await Promise.all(servers.splice(0).map((s) => new Promise<void>((r) => s.close(() => r())))) })
/** a stand-in whisper-server that says what it heard, and counts its requests */
async function whisper(text = 'ဝှစ်ပါ ကြားတာ') {
  let asked = 0
  const server = createServer((req, res) => {
    req.resume()
    req.on('end', () => { asked++; res.setHeader('content-type', 'application/json'); res.end(JSON.stringify({ language: 'burmese', detected_language: 'burmese', detected_language_probability: 0.95, segments: [{ start: 0.2, end: 2, text: ` ${text}`, avg_logprob: -0.2, no_speech_prob: 0.01 }] })) })
  })
  servers.push(server)
  await new Promise<void>((r) => server.listen(0, '127.0.0.1', r))
  return { url: async () => `http://127.0.0.1:${(server.address() as AddressInfo).port}`, asked: () => asked }
}
const chunk = (track: 'me' | 'them', startMs: number, sec = 4): Chunk => ({ track, startMs, samples: new Float32Array(16000 * sec), clearMs: sec * 800 })
const says = (start = 0.5): BurmeseToken[] => [{ text: 'မင်္ဂ', start, end: start + 0.1 }, { text: 'လာ', start: start + 0.12, end: start + 0.2 }, { text: 'ပါ', start: start + 0.24, end: start + 0.3 }]

describe('reading Burmese in a meeting', () => {
  it("gives lines on meeting time with the phrases as words, like whisper's", async () => {
    const read = createBurmeseReader(async () => says())
    const r = await read(chunk('them', 60_000))
    expect(r.lines).toEqual([{ track: 'them', startMs: 60_500, endMs: 60_800, text: 'မင်္ဂလာပါ', words: [{ text: ' မင်္ဂလာပါ', startMs: 60_500, endMs: 60_800 }] }])
    expect(r.text).toBe('မင်္ဂလာပါ')
  })
  it('reads Burmese picked as the spoken language with the Burmese model, and nothing else with it', async () => {
    const w = await whisper()
    let reads = 0
    const heard: string[] = []
    let language = 'my'
    const t = createTranscriber({ url: w.url, language: () => language, burmese: { read: async () => { reads++; return says() } }, onLanguage: (_t, l) => heard.push(l) })
    expect((await t(chunk('me', 0))).map((l) => l.text)).toEqual(['မင်္ဂလာပါ'])
    expect((await t(chunk('them', 0), { partial: true })).map((l) => l.text)).toEqual(['မင်္ဂလာပါ'])
    expect([reads, w.asked()]).toEqual([2, 0])
    expect(heard).toEqual(['burmese'])
    // English picked: whisper as always
    language = 'en'
    await t(chunk('me', 5000))
    expect([reads, w.asked()]).toEqual([2, 1])
  })
  it('lets whisper read a chunk the Burmese model fails on, and the track once it failed twice in a row', async () => {
    const w = await whisper()
    let reads = 0
    const failed: unknown[] = []
    const t = createTranscriber({ url: w.url, language: () => 'my', burmese: { read: async () => { reads++; if (reads <= 2) throw new Error('crashed'); return says() }, onFailed: (f) => failed.push(f) } })
    expect((await t(chunk('me', 0))).map((l) => l.text)).toEqual(['ဝှစ်ပါ ကြားတာ'])
    expect(failed).toEqual([])
    await t(chunk('me', 5000))
    expect(failed).toEqual([{ track: 'me', error: new Error('crashed'), never: true }])
    // whisper keeps the track; the other track still has the Burmese model
    await t(chunk('me', 10_000))
    expect((await t(chunk('them', 0))).map((l) => l.text)).toEqual(['မင်္ဂလာပါ'])
    expect([reads, w.asked()]).toEqual([3, 3])
  })
  it('in Multi-language, takes over a track once whisper locked it on Burmese', async () => {
    const w = await whisper('ဒီနေ့ အစည်းအဝေး စတင်ပါမယ်')
    let reads = 0
    const t = createTranscriber({ url: w.url, burmese: { read: async () => { reads++; return says() } } })
    await t(chunk('them', 0))
    expect([reads, w.asked()]).toEqual([0, 1])
    expect((await t(chunk('them', 5000))).map((l) => l.text)).toEqual(['မင်္ဂလာပါ'])
    expect([reads, w.asked()]).toEqual([1, 1])
  })
})
