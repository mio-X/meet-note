import { describe, expect, it } from 'vitest'
import { NaraDecoder, NaraLM, SyllableGate, naraChunks, normalize, topRows } from '../src/main/asr/naraDecoder'

/** a tiny language model in language.lm's format: unigrams only */
function lm(vocab: string[]): Buffer {
  const header = Buffer.from(JSON.stringify({ format: 1, keyWidth: 1, vocab, blocks: [{ count: vocab.length, offset: 0 }] }))
  const records = Buffer.alloc(vocab.length * 9)
  vocab.forEach((_, i) => { records.writeUInt8(i, i * 9); records.writeFloatLE(-1, i * 9 + 1); records.writeFloatLE(0, i * 9 + 5) })
  const head = Buffer.alloc(12); head.write('NARALM01', 0, 'latin1'); head.writeUInt32LE(header.length, 8)
  return Buffer.concat([head, header, records])
}

describe('Meet Note: Nara SAR decoding', () => {
  it('writes only Burmese syllables that can exist', () => {
    const g = new SyllableGate()
    const start = (g as unknown as { step(g: string, c: string): string | null }).step('1', ' ')!
    const run = (text: string) => { let st: string | null = start; for (const ch of text) { st = st === null ? null : g.step(st, ch) } return st !== null && g.canFinish(st) }
    expect(run('မင်္ဂလာပါ')).toBe(true)
    expect(run('ကျောင်း')).toBe(true)
    expect(run('ာက')).toBe(false)
    expect(run('ကိိ')).toBe(false)
  })
  it('reads CTC frames into text, blanks and repeats folded, through the language model', () => {
    const vocab = ['<unk>', '<s>', '</s>', '▁', 'က', 'ာ']
    const d = new NaraDecoder(new Map([[1, 'က'], [2, 'ာ'], [3, ' ']]), new NaraLM(lm(vocab)))
    const frame = (best: number): [number, number][] => [[best, 0], ...[0, 1, 2, 3].filter((i) => i !== best).map((i) => [i, -10] as [number, number])]
    expect(d.decode([1, 1, 0, 2, 0, 3, 1, 2].map(frame))).toBe('ကာ ကာ')
  })
  it('keeps the ten best tokens of a frame, lower id first at a tie', () => {
    const logits = new Float32Array(12).fill(0); logits[5] = 3; logits[2] = 3; logits[7] = 2
    expect(topRows(logits, 1, 12)[0].slice(0, 3).map(([i]) => i)).toEqual([2, 5, 7])
  })
  it('cuts long audio at quiet points, never over 10 s', () => {
    const s = new Float32Array(16000 * 25).map((_, i) => (Math.floor(i / 16000) % 7 === 6 ? 0 : 0.5))
    const cuts = naraChunks(s.length, s)
    expect(cuts.at(-1)![1]).toBe(s.length)
    for (const [a, b] of cuts) expect(b - a).toBeLessThanOrEqual(160000)
    const n = normalize(Float32Array.from([1, 2, 3]))
    expect(Math.abs(n.reduce((x, y) => x + y, 0))).toBeLessThan(1e-5)
  })
})
