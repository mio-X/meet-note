import { describe, expect, it } from 'vitest'
import { cleanLine, cleanLines, isBackchannel, readClean } from '../src/shared/cleanRead'
import { isBurmeseText, syllables } from '../src/shared/cleanBurmese'

describe('Clean read: Burmese', () => {
  it('cuts Burmese into syllables without breaking killed or stacked consonants', () => {
    expect(syllables('အဆင့်ဌာနဆိုင်ရာများနဲ့')).toEqual(['အ', 'ဆင့်', 'ဌာ', 'န', 'ဆိုင်', 'ရာ', 'များ', 'နဲ့'])
    expect(syllables('ကျောင်းအပ်နှံရေး')).toEqual(['ကျောင်း', 'အပ်', 'နှံ', 'ရေး'])
  })
  it('tells Burmese from other text', () => {
    expect(isBurmeseText('ဟုတ်ကဲ့ Zoom')).toBe(true)
    expect(isBurmeseText('Okay, see you')).toBe(false)
  })
  it('takes out filler phrases and says a repeated phrase once', () => {
    expect(cleanLine('အင်း ဟုတ်ကဲ့ ဟုတ်ကဲ့ အဲ ဒီနေ့အစည်းအဝေးကိုစပါမယ်', false)).toBe('ဟုတ်ကဲ့ ဒီနေ့အစည်းအဝေးကိုစပါမယ်။')
    expect(cleanLine('အင်း အဲ', false)).toBe('')
    expect(cleanLine('ဟုတ်ဟုတ်ဟုတ်', false)).toBe('ဟုတ်')
  })
  it('never cuts a filler sound out of a word', () => {
    expect(cleanLine('အဲဒါကိုပြင်ရမယ်', false)).toBe('အဲဒါကိုပြင်ရမယ်။')
  })
  it('closes a statement with ။ but not a question', () => {
    expect(cleanLine('သိရှိရပါတယ်', false)).toBe('သိရှိရပါတယ်။')
    expect(cleanLine('ဘယ်တော့စမလဲ', false)).toBe('ဘယ်တော့စမလဲ')
    expect(cleanLine('နေပြည်တော်ကောင်စီ', false)).toBe('နေပြည်တော်ကောင်စီ')
  })
  it('knows a Burmese yes from a line with content', () => {
    expect(isBackchannel('ဟုတ်')).toBe(true)
    expect(isBackchannel('အင်း ဟုတ်ကဲ့ပါ')).toBe(true)
    expect(isBackchannel('အေး အေး')).toBe(true)
    expect(isBackchannel('ဟုတ်ကဲ့ ဒီနေ့')).toBe(false)
    expect(isBackchannel('ပါ')).toBe(false)
  })
  it('leaves out the yeses between lines, even from the same voice, but keeps one that answers a question', () => {
    const at = (s: number, text: string) => ({ track: 'mic', startMs: s * 1000, endMs: s * 1000 + 900, text })
    const lines = [at(0, 'ဒီနေ့အစည်းအဝေးကိုစပါမယ်'), at(2, 'ဟုတ်'), at(3, 'ဟုတ်ကဲ့'), at(4, 'ပထမအချက်ကတော့ဘတ်ဂျက်ပါ'), at(6, 'အဆင်ပြေလား'), at(7, 'ဟုတ်ကဲ့ ပြေပါတယ်'), at(9, 'ဟုတ်')]
    expect(cleanLines(lines, false).map((l) => l.text)).toEqual(['ဒီနေ့အစည်းအဝေးကိုစပါမယ်။', 'ပထမအချက်ကတော့ဘတ်ဂျက်ပါ။', 'အဆင်ပြေလား', 'ဟုတ်ကဲ့ ပြေပါတယ်။'])
    expect(readClean([at(0, 'အဆင်ပြေလား'), at(1, 'ဟုတ်')]).map((l) => l.text)).toEqual(['အဆင်ပြေလား', 'ဟုတ်'])
  })
})
