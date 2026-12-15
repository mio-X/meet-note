/**
 * Meet Note: Nara SAR's final decoder (YeeNyunn/nara-sar sar_decoder.py and sar_syllables.py, Apache 2.0), ported
 * as it is: CTC prefix beam search (beam 16, top 10, LM weight 0.6) with its character 6-gram LM (language.lm,
 * "NARALM01") and its rules for which Burmese syllables can be written. Tests check it against the Python.
 */

const CONS = 'က-အ', INDEP = 'ဣ-ဪ', SYMBOL = '၌၍၎၏', ASAT = '်', MEDIALS = 'ျြွှ', TONES = '့း'
const MARKS = 'ါာိီုူေဲံ့းျြွှ်္', EXTRA_CONS = 'ဿၐ-ၙ', VIRAMA = '္'
const ONSET = `${CONS}${INDEP}${SYMBOL}${EXTRA_CONS}`
const POLICED = new RegExp(`^[${ONSET}ါ-ှ]`, 'u')
const DOUBLE = new RegExp(`([${MARKS}])\\1`, 'u')
const PILEUP = /[ုူ]{2,}|[ိီ]{2,}|[ာါ]{2,}|[ေဲ]{2,}/u
const ASAT_OK = new RegExp(`(?:[${CONS}${EXTRA_CONS}${INDEP}][${MEDIALS}]*|[ာါ])[${TONES}]?${ASAT}`, 'u')
const MEDIAL_ORDER = /^ျ?ြ?ွ?ှ?$/u
const NO_NUCLEUS = new RegExp(`^[${ONSET}][${MEDIALS}]*${ASAT}[${TONES}]?$`, 'u')
const AFTER_ASAT = new RegExp(`${ASAT}[${ONSET}]`, 'u')
const ONSET_RE = new RegExp(`^[${ONSET}]`, 'u')
const MAX_SYL = 10
const WORD_RESET = new Set([' ', '\t', '\n', '\r', '\xa0', '​', '။', '၊'])

/** length in code points, as Python counts */
const len = (s: string) => [...s].length

function marksOk(s: string): boolean {
  if (DOUBLE.test(s) || PILEUP.test(s) || AFTER_ASAT.test(s)) return false
  if (s.split(ASAT).length - 1 > 2) return false
  return MEDIAL_ORDER.test([...s].filter((c) => MEDIALS.includes(c)).join(''))
}
function asatOk(s: string): boolean {
  for (let i = s.indexOf(ASAT); i >= 0; i = s.indexOf(ASAT, i + 1)) if (!ASAT_OK.test(s.slice(0, i + 1))) return false
  return true
}
function syllableOk(s: string, wordInitial: boolean): boolean {
  if (!s || len(s) > MAX_SYL || !ONSET_RE.test(s) || s.endsWith(VIRAMA) || !marksOk(s) || !asatOk(s)) return false
  return !(wordInitial && NO_NUCLEUS.test(s))
}
const feasible = (s: string) => len(s) <= MAX_SYL && marksOk(s) && asatOk(s) && ONSET_RE.test(s)

/** a set of (syllable so far, word-initial) pairs, kept as one string key */
type Gate = string
const gateKey = (pairs: [string, boolean][]) => [...new Set(pairs.map(([b, w]) => `${w ? 1 : 0}${b}`))].sort().join('\u0000')
const gatePairs = (g: Gate): [string, boolean][] => g.split('\u0000').map((p) => [p.slice(1), p[0] === '1'])
const START: Gate = gateKey([['', true]])

export class SyllableGate {
  private steps = new Map<string, Gate | null>()
  private dones = new Map<string, boolean>()
  private done(b: string, w: boolean) { const k = `${w ? 1 : 0}${b}`; let v = this.dones.get(k); if (v === undefined) this.dones.set(k, v = syllableOk(b, w)); return v }
  step(g: Gate, ch: string): Gate | null {
    const key = `${g}\u0001${ch}`
    const have = this.steps.get(key)
    if (have !== undefined) return have
    const pairs = gatePairs(g)
    let out: Gate | null
    if (!POLICED.test(ch)) out = pairs.some(([b, w]) => b === '' || this.done(b, w)) ? gateKey([['', WORD_RESET.has(ch)]]) : null
    else {
      const next: [string, boolean][] = []
      for (const [b, w] of pairs) {
        const grown = b + ch
        if (feasible(grown)) next.push([grown, w])
        const nw = b === '' ? w : false
        if ((b === '' || this.done(b, w)) && feasible(ch)) next.push([ch, nw])
      }
      out = next.length ? gateKey(next) : null
    }
    if (this.steps.size > 200_000) this.steps.clear()
    this.steps.set(key, out)
    return out
  }
  canFinish(g: Gate) { return gatePairs(g).some(([b, w]) => b === '' || this.done(b, w)) }
}

/** language.lm: "NARALM01", a JSON header, then per order sorted records of (ids as big-endian keys, log10 p, backoff) */
export class NaraLM {
  private vocab = new Map<string, number>()
  private unknown: number
  readonly bos: number[]
  private blocks: { offset: number; count: number }[]
  private width: number
  private start: number
  private cache = new Map<string, [number, number] | null>()
  private advances = new Map<string, [number, number[]]>()
  constructor(private data: Buffer) {
    if (data.toString('latin1', 0, 8) !== 'NARALM01') throw new Error('Invalid SAR language model')
    const n = data.readUInt32LE(8)
    const header = JSON.parse(data.toString('utf8', 12, 12 + n)) as { vocab: string[]; blocks: { offset: number; count: number }[]; keyWidth: number }
    header.vocab.forEach((w, i) => this.vocab.set(w, i))
    this.unknown = this.vocab.get('<unk>')!
    this.bos = [this.vocab.get('<s>')!]
    this.blocks = header.blocks; this.width = header.keyWidth; this.start = 12 + n
  }
  private lookup(ids: number[]): [number, number] | null {
    if (!ids.length || ids.length > this.blocks.length) return null
    const k = ids.join(',')
    const have = this.cache.get(k)
    if (have !== undefined) return have
    const block = this.blocks[ids.length - 1], w = this.width
    const key = Buffer.alloc(ids.length * w)
    ids.forEach((id, i) => key.writeUIntBE(id, i * w, w))
    const size = key.length + 8, first = this.start + block.offset
    let low = 0, high = block.count, found: [number, number] | null = null
    while (low < high) {
      const mid = (low + high) >> 1, at = first + mid * size
      // the record against the key
      const c = this.data.compare(key, 0, key.length, at, at + key.length)
      if (c < 0) low = mid + 1
      else if (c > 0) high = mid
      else { found = [this.data.readFloatLE(at + key.length), this.data.readFloatLE(at + key.length + 4)]; break }
    }
    if (this.cache.size > 500_000) this.cache.clear()
    this.cache.set(k, found)
    return found
  }
  /** the score of `char` after `state` (up to 5 ids back), and the state after it */
  advance(state: number[], char: string): [number, number[]] {
    const k = `${state.join(',')}|${char}`
    const have = this.advances.get(k)
    if (have) return have
    const index = this.vocab.get(char === ' ' ? '▁' : char) ?? this.unknown
    let history = state, backoff = 0, score: number
    for (;;) {
      const found = this.lookup([...history, index])
      if (found) { score = backoff + found[0]; break }
      if (!history.length) throw new Error('Missing SAR language-model unigram')
      const context = this.lookup(history)
      if (context) backoff += context[1]
      history = history.slice(1)
    }
    const out: [number, number[]] = [score, [...state, index].slice(-5)]
    if (this.advances.size > 200_000) this.advances.clear()
    this.advances.set(k, out)
    return out
  }
}

const logsum = (a: number, b: number) => a === -Infinity ? b : b === -Infinity ? a : Math.max(a, b) + Math.log(Math.exp(a - Math.max(a, b)) + Math.exp(b - Math.max(a, b)))

/** the 10 best tokens of each frame, best first, lower id first at a tie (numpy's stable argsort) */
export function topRows(logits: Float32Array, frames: number, vocab: number, k = 10): [number, number][][] {
  const rows: [number, number][][] = []
  for (let f = 0; f < frames; f++) {
    const base = f * vocab, best: [number, number][] = []
    for (let i = 0; i < vocab; i++) {
      const v = logits[base + i]
      if (best.length === k && v <= best[k - 1][1]) continue
      let at = best.length
      while (at > 0 && best[at - 1][1] < v) at--
      best.splice(at, 0, [i, v])
      if (best.length > k) best.pop()
    }
    rows.push(best)
  }
  return rows
}

type Beam = [pb: number, pnb: number, lm: number, state: number[], gate: Gate]

export class NaraDecoder {
  private gate = new SyllableGate()
  constructor(private id2char: Map<number, string>, private lm: NaraLM) {}
  decode(rows: [number, number][][]): string {
    let beams = new Map<string, Beam>([['', [0, -Infinity, 0, this.lm.bos, START]]])
    for (const row of rows) {
      const candidates = row.slice(0, 10)
      const shift = candidates[0][1]
      const following = new Map<string, Beam>()
      const item = (p: string) => { let it = following.get(p); if (!it) following.set(p, it = [-Infinity, -Infinity, 0, [], START]); return it }
      for (const [prefix, [pb, pnb, lmScore, state, cs]] of beams) {
        const total = logsum(pb, pnb)
        const last = prefix ? (/[\udc00-\udfff]/.test(prefix.slice(-1)) ? prefix.slice(-2) : prefix.slice(-1)) : undefined
        for (const [index, value] of candidates) {
          const lp = value - shift
          if (index === 0) {
            const it = item(prefix)
            it[0] = logsum(it[0], total + lp); it[2] = lmScore; it[3] = state; it[4] = cs
            continue
          }
          const char = this.id2char.get(index)
          if (char === undefined) continue
          const nextCs = this.gate.step(cs, char)
          if (nextCs === null) continue
          const [nextScore, nextState] = this.lm.advance(state, char)
          const nextPrefix = prefix + char
          let probability: number
          if (char === last) {
            const it = item(prefix)
            it[1] = logsum(it[1], pnb + lp); it[2] = lmScore; it[3] = state; it[4] = cs
            probability = pb + lp
          } else probability = total + lp
          const it = item(nextPrefix)
          it[1] = logsum(it[1], probability); it[2] = lmScore + nextScore; it[3] = nextState; it[4] = nextCs
        }
      }
      if (!following.size) throw new Error('SAR final decoder has no legal beam')
      const score = (b: Beam) => logsum(b[0], b[1]) + 0.6 * b[2]
      beams = new Map([...following].map((e) => [e, score(e[1])] as const).sort((a, b) => a[1] > b[1] ? -1 : a[1] < b[1] ? 1 : 0).slice(0, 16).map(([e]) => e))
    }
    const all = [...beams], legal = all.filter(([, b]) => this.gate.canFinish(b[4]))
    const pick = legal.length ? legal : all
    let best = pick[0]
    for (const e of pick) if (logsum(e[1][0], e[1][1]) + 0.6 * e[1][2] > logsum(best[1][0], best[1][1]) + 0.6 * best[1][2]) best = e
    return best[0]
  }
}

/** zero mean, unit variance (epsilon 1e-5), as Nara SAR was trained */
export function normalize(samples: Float32Array): Float32Array {
  let mean = 0
  for (const v of samples) mean += v
  mean /= samples.length || 1
  let sq = 0
  for (const v of samples) sq += (v - mean) ** 2
  const scale = 1 / Math.sqrt(sq / (samples.length || 1) + 1e-5)
  return Float32Array.from(samples, (v) => (v - mean) * scale)
}

/** cuts of at most 10 s, at the quietest 200 ms of the last 2 s before each limit (transcribe.py's chunks) */
export function naraChunks(n: number, samples: Float32Array): [number, number][] {
  const out: [number, number][] = []
  for (let start = 0; start < n;) {
    let end = Math.min(start + 160000, n)
    if (end < n) {
      const limit = end
      let quietest = Infinity
      for (let at = limit - 32000; at <= limit - 3200; at += 320) {
        let e = 0
        for (let i = at; i < at + 3200; i++) e += samples[i] * samples[i]
        if (e < quietest) { quietest = e; end = Math.max(start + 128000, at + 1600) }
      }
    }
    if (n - end < 4000) end = n
    out.push([start, end])
    start = end
  }
  return out
}
