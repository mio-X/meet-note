import { createHash } from 'node:crypto'
import { mkdtempSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { afterEach, expect, it, vi } from 'vitest'
import { createSpeechModels, SPEECH_MODELS } from '../src/main/speechModels'

const roots: string[] = []
afterEach(() => { for (const r of roots.splice(0)) rmSync(r, { recursive: true, force: true }) })
const root = () => { const r = mkdtempSync(join(tmpdir(), 'speech-')); roots.push(r); return r }

it('Meet Note: downloads a Burmese model on request, checks it, and removes it', async () => {
  const body = Buffer.from('model bytes')
  const sum = createHash('sha256').update(body).digest('hex')
  const m = { ...SPEECH_MODELS[0], files: SPEECH_MODELS[0].files.map((f) => ({ ...f, sha256: sum, bytes: body.length })) }
  const release = vi.fn()
  const s = createSpeechModels({ root: root(), models: [m], fetch: async () => new Response(body), release })
  expect(s.list()[0].state).toBe('missing')
  expect(s.dir('main')).toBeUndefined()
  expect(s.download(m.id)).toBe('started')
  await vi.waitFor(() => expect(s.list()[0].state).toBe('ready'))
  expect(s.dir('main')).toBeTruthy()
  expect(s.remove(m.id)).toBe('removed')
  expect(release).toHaveBeenCalledWith('main')
  expect(s.list()[0].state).toBe('missing')
})

it('Meet Note: a damaged download is not used, and says why', async () => {
  const s = createSpeechModels({ root: root(), fetch: async () => new Response('wrong bytes') })
  expect(s.list().length).toBeGreaterThanOrEqual(3)
  s.download(SPEECH_MODELS[1].id)
  await vi.waitFor(() => expect(s.list()[1].state).toBe('failed'))
  expect(s.list()[1].error).toMatch(/checksum/)
  expect(s.dir('openslr80')).toBeUndefined()
})

it('Meet Note: the models come from this repository\'s releases, and Raj from Hugging Face at a pinned revision', () => {
  for (const m of SPEECH_MODELS) for (const f of m.files) {
    expect(f.url).toMatch(/^https:\/\/(github\.com\/mio-X\/meet-note\/releases\/download\/(burmese-model-|raj-runtime-|nara-sar-)|huggingface\.co\/aungzaythant\/Raj-1\.7B\/resolve\/[0-9a-f]{40}\/)/)
    expect(f.sha256).toMatch(/^[0-9a-f]{64}$/)
    expect(f.bytes).toBeGreaterThan(0)
  }
})
