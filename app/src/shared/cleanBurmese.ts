/**
 * Clean read for Burmese. Burmese is written without spaces between words, and the Burmese model puts a space only
 * where the speaker paused, so the English word rules in cleanRead.ts can't see anything to clean. Here a line is cut
 * into syllables (the unit the model hears) and pause-separated phrases instead. As with English, it is careful: a
 * phrase goes only when every syllable in it is a sound of thinking aloud, and words are never cut apart.
 */

/** a consonant, independent vowel, Myanmar digit or a letter that starts a syllable */
const STARTS = /[က-ဪဿ၀-၉၌-၏]/
const ASAT = '်', VIRAMA = '္'
const MYANMAR = /[က-႟]/g
const LETTERS = /\p{L}/gu

/** Whether a line is mostly Myanmar script */
export function isBurmeseText(text: string): boolean {
  const my = text.match(MYANMAR)?.length ?? 0
  return my > 0 && my >= (text.match(LETTERS)?.length ?? 0) / 2
}

/** the consonant at `i` is killed (်), with or without a dot below (့) before the mark, or stacked (္) */
const killed = (chars: string[], i: number) => chars[i + 1] === ASAT || chars[i + 1] === VIRAMA || (chars[i + 1] === '\u1037' && chars[i + 2] === ASAT)

/** One phrase cut into syllables: a new one starts at a consonant that isn't stacked (္) or killed (်) */
export function syllables(phrase: string): string[] {
  const out: string[] = []
  const chars = [...phrase]
  chars.forEach((c, i) => {
    const starts = STARTS.test(c) && chars[i - 1] !== VIRAMA && !killed(chars, i)
    if (!out.length || starts || /[\s၊။]/.test(c) || /[\s၊။]/.test(chars[i - 1] ?? '')) out.push(c)
    else out[out.length - 1] += c
  })
  return out.filter((s) => s.trim())
}

/** sounds that are only thinking aloud */
const FILLERS = new Set(['အင်း', 'အဲ', 'အဲ့', 'အော်', 'ဟင်', 'ဟမ်', 'အမ်', 'အ', 'အာ', 'အို', 'ဟာ'])
/** a listener's yes, and the polite bits that come with it ("ဟုတ်ကဲ့ပါ", "ဟုတ်တယ်နော်", "အေးပါ") */
const BACKCHANNEL = new Set([...FILLERS, 'ဟုတ်', 'ကဲ့', 'တယ်', 'အေး', 'ပါ', 'နော်', 'ပေါ့', 'ရှင်', 'ခင်', 'ဗျာ', 'ဗျ', 'မှန်', 'တာ', 'ပဲ', 'လေ', 'ကောင်း', 'သိ', 'ပြီ', 'ရ'])
/** …but it must hold one of these to be a yes at all */
const AGREES = ['ဟုတ်', 'အင်း', 'အေး', 'အော်', 'မှန်', 'ကောင်း', 'သိ']
/** a question ends on these */
const ASKS = new Set(['လား', 'လဲ', 'နည်း', 'သလဲ', 'မလဲ'])
/** a statement ends on these: Clean closes the line with ။ */
const ENDS = new Set(['တယ်', 'မယ်', 'ပြီ', 'ပါ', 'ရှင်', 'ဗျာ', 'ဗျ', 'နော်', 'ပေါ့', 'သည်', 'မည်', 'ခင်ဗျာ', 'လေ'])

const phrasesOf = (text: string) => text.trim().split(/\s+/).filter(Boolean)
const bare = (s: string) => s.replace(/[၊။?!.,]/g, '')
const fillerOnly = (phrase: string) => { const s = syllables(bare(phrase)); return s.length > 0 && s.every((x) => FILLERS.has(x)) }

/** the same syllable three or more times in a row is said once ("ဟုတ်ဟုတ်ဟုတ်" → "ဟုတ်"); twice can be a word */
function collapseRuns(phrase: string): string {
  const s = syllables(phrase), out: string[] = []
  for (let i = 0; i < s.length;) {
    let j = i + 1
    while (j < s.length && s[j] === s[i]) j++
    out.push(...(j - i >= 3 ? [s[i]] : s.slice(i, j)))
    i = j
  }
  return out.join('')
}

/** One Burmese line read clean: filler phrases out, a phrase said again straight after said once, ။ at a statement's end */
export function cleanBurmeseLine(text: string): string {
  const out: string[] = []
  for (const p of phrasesOf(text)) {
    if (fillerOnly(p)) continue
    const phrase = collapseRuns(p)
    if (bare(out.at(-1) ?? '') === bare(phrase)) continue
    out.push(phrase)
  }
  let line = out.join(' ')
  const last = syllables(bare(line)).at(-1)
  if (line && !/[။?!.]$/.test(line) && last && ENDS.has(last)) line += '။'
  return line
}

/** A short Burmese line that only acknowledges ("ဟုတ်ကဲ့", "အင်း ဟုတ်တယ်", "အေး အေး"): never a question or one with content */
export function isBurmeseBackchannel(text: string): boolean {
  const s = phrasesOf(text).flatMap((p) => syllables(bare(p)))
  if (!s.length || s.length > 8 || /[?၀-၉\p{N}]/u.test(text)) return false
  return s.every((x) => BACKCHANNEL.has(x)) && s.some((x) => AGREES.includes(x))
}

/** whether a Burmese line asks something */
export const asksBurmese = (text: string) => { const last = syllables(bare(text)).at(-1); return /\?\s*$/.test(text) || (!!last && ASKS.has(last)) }
