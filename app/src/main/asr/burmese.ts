import type { HeardSegment } from './parakeet'

/**
 * Burmese speech (Meet Note): freococo/myanmar_asr (Apache 2.0), a Conformer trained on Burmese only, exported to ONNX
 * (burmese/export_onnx.py) and run by onnxruntime in a utility process of its own (burmeseWorker.ts). It reads Burmese
 * far better than whisper, which writes little of it. Whisper stays as the backup: when Burmese is not the language,
 * and when the Burmese model fails. This file is the plain logic: which language, and what its output turns into.
 */

/** whisper's code for Burmese, as the spoken language is picked (shared/spoken.ts) */
export const BURMESE = 'my'
/** whisper's name for it when it hears it (its guesses name languages in full) */
const NAMES = new Set(['burmese', 'myanmar'])

/** Is this Burmese? A code ("my"), a locale ("my-MM") or whisper's name for it ("burmese"). */
export function isBurmese(language: string | null | undefined): boolean {
  if (!language) return false
  const l = language.trim().toLowerCase()
  return NAMES.has(l) || l.split(/[-_]/)[0] === BURMESE
}

/** one CTC output frame: 10 ms mel hop, subsampled 4 times */
export const FRAME_S = 0.04
/** CTC's blank (vocab.json: "<blank>": 0) and the unknown token ("<unk>": 1), which is not text */
const BLANK = 0
const UNK = 1

/** a syllable as the model gives it, with seconds into the audio it was read from */
export type BurmeseToken = { text: string; start: number; end: number }

/**
 * Greedy CTC: the model's best token per frame (its `ids` output), repeats collapsed and blanks dropped. Each syllable
 * keeps the frames it was read on, so lines and words get times like whisper's.
 */
export function ctcTokens(ids: ArrayLike<number | bigint>, vocab: readonly string[], frameS = FRAME_S): BurmeseToken[] {
  const out: BurmeseToken[] = []
  let prev = -1
  /** the previous frame's token was written (not a blank, unknown or out of the vocabulary) */
  let wrote = false
  for (let f = 0; f < ids.length; f++) {
    const id = Number(ids[f])
    if (id === prev) { if (wrote) out.at(-1)!.end = (f + 1) * frameS; continue }
    prev = id
    wrote = false
    if (id === BLANK || id === UNK) continue
    const text = vocab[id]
    // an id past the vocabulary would be a model and vocabulary that don't belong together: nothing to write for it
    if (!text) continue
    out.push({ text, start: f * frameS, end: (f + 1) * frameS })
    wrote = true
  }
  return out
}

/** a pause this long between syllables is a space: Burmese writes no space inside a phrase, one between phrases */
export const PHRASE_GAP_S = 0.3
/** a pause this long starts a new line */
export const LINE_GAP_S = 1.0

/**
 * Syllables into lines the way Burmese is written: joined with no space inside a phrase, a space where the speaker
 * paused, and a new line after a longer pause. The words of a line are its phrases. Texts start with a space, like
 * whisper's segments and words, so everything after reads both the same way.
 */
export function burmeseSegments(tokens: BurmeseToken[], phraseGap = PHRASE_GAP_S, lineGap = LINE_GAP_S): HeardSegment[] {
  const out: HeardSegment[] = []
  let line: HeardSegment | undefined
  let word: { word: string; start: number; end: number } | undefined
  let last: BurmeseToken | undefined
  for (const t of tokens) {
    const gap = last ? t.start - last.end : Infinity
    if (!line || gap >= lineGap) {
      line = { start: t.start, end: t.end, text: '', words: [] }
      out.push(line)
      word = undefined
    }
    if (!word || gap >= phraseGap) {
      word = { word: ' ', start: t.start, end: t.end }
      line.words!.push(word)
      line.text += ' '
    }
    word.word += t.text
    word.end = t.end
    line.text += t.text
    line.end = t.end
    last = t
  }
  return out
}
