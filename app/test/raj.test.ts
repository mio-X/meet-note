import { describe, expect, it, vi } from 'vitest'
import { createRajRecognizer, rajText, wav } from '../src/main/asr/rajProcess'
import { createTextReader } from '../src/main/asr/transcribe'

describe('Meet Note: Raj', () => {
  it('keeps only the words of a Qwen3-ASR answer', () => {
    expect(rajText('language None<asr_text>မင်္ဂလာပါ။')).toBe('မင်္ဂလာပါ။')
    expect(rajText('language Burmese<asr_text>ဟုတ်ကဲ့</asr_text>')).toBe('ဟုတ်ကဲ့')
    expect(rajText('language None')).toBe('')
  })
  it('writes 16 kHz mono 16-bit WAV', () => {
    const w = wav(new Float32Array([0, 1, -1]))
    expect(w.toString('ascii', 0, 4)).toBe('RIFF')
    expect(w.readUInt32LE(24)).toBe(16000)
    expect(w.length).toBe(50)
    expect(w.readInt16LE(46)).toBe(32767)
  })
  it('makes timed lines of sentences from text with no timings', async () => {
    const read = createTextReader(async () => 'ဒီနေ့အစည်းအဝေးကိုစပါမယ်။ ပထမအချက် ဘတ်ဂျက်ပါ။')
    const r = await read({ track: 'them', startMs: 10_000, samples: new Float32Array(16000 * 10).fill(0.1) })
    expect(r.lines.map((l) => l.text.trim())).toEqual(['ဒီနေ့အစည်းအဝေးကိုစပါမယ်။', 'ပထမအချက် ဘတ်ဂျက်ပါ။'])
    expect(r.lines[0].startMs).toBe(10_000)
    expect(r.lines[1].endMs).toBeLessThanOrEqual(20_000)
    expect(r.lines[1].startMs).toBeGreaterThan(r.lines[0].startMs)
  })
  it('starts llama-server once, sends the audio, and falls back to the processor when the graphics card fails', async () => {
    const spawned: string[][] = []
    let healthy = false
    const spawn = vi.fn((_exe: string, args: string[]) => {
      spawned.push(args)
      const handlers: Record<string, (c: number) => void> = {}
      const first = spawned.length === 1
      // the first try (graphics card) ends while loading; the second loads
      if (first) setTimeout(() => handlers.exit?.(1), 5); else healthy = true
      return { kill: () => true, on: (e: string, f: (c: number) => void) => { handlers[e] = f }, stderr: null } as never
    })
    const fetch = vi.fn(async (url: string) => url.endsWith('/health')
      ? new Response('', { status: healthy ? 200 : 503 })
      : Response.json({ choices: [{ message: { content: 'language None<asr_text>ဟုတ်ကဲ့ပါ' } }] }))
    const raj = createRajRecognizer({ dir: '/m', spawn, fetch, port: async () => 9999 })
    expect(await raj.readText!(new Float32Array(1600))).toBe('ဟုတ်ကဲ့ပါ')
    expect(await raj.readText!(new Float32Array(1600))).toBe('ဟုတ်ကဲ့ပါ')
    expect(spawn).toHaveBeenCalledTimes(2)
    expect(spawned[0]).not.toContain('-ngl')
    expect(spawned[1]).toEqual(expect.arrayContaining(['-ngl', '0']))
    raj.stop()
  })
})
