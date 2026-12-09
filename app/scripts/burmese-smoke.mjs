// Meet Note: the Burmese model loads in onnxruntime on this computer and answers like the app expects: one token per
// 40 ms frame, and nothing but blanks for a quiet room (digital silence may give one filler syllable, "အင်း"). Usage: node scripts/burmese-smoke.mjs [resources/burmese]
import { readFileSync } from 'node:fs'
import { dirname, join } from 'node:path'
import { fileURLToPath } from 'node:url'
import ort from 'onnxruntime-node'

const dir = process.argv[2] ?? join(dirname(fileURLToPath(import.meta.url)), '..', 'resources', 'burmese')
const tokens = JSON.parse(readFileSync(join(dir, 'tokens.json'), 'utf8'))
if (tokens.length !== 2566 || tokens[0] !== '<blank>') throw new Error(`tokens.json is not the model's vocabulary (${tokens.length} tokens)`)
const t0 = Date.now()
const session = await ort.InferenceSession.create(join(dir, 'myanmar_asr.onnx'), { executionProviders: ['cpu'] })
console.log(`loaded in ${Date.now() - t0} ms`)
for (const [what, samples] of [['10 s of silence', new Float32Array(160_000)], ['10 s of quiet noise', Float32Array.from({ length: 160_000 }, () => (Math.random() - 0.5) * 0.002)]]) {
  const t = Date.now()
  const out = await session.run({ audio: new ort.Tensor('float32', samples, [1, samples.length]) })
  const ids = Array.from(out.ids.data, Number)
  const frames = ids.length
  // 10 s: 1001 mel frames, subsampled twice by 2: 251
  if (frames !== 251) throw new Error(`${what}: ${frames} frames, not 251`)
  const words = ids.filter((i) => i > 1).length
  console.log(`${what}: ${frames} frames in ${Date.now() - t} ms, ${words} frames with a syllable`)
  if (what.includes('noise') && words) throw new Error('the model hears syllables in quiet noise')
  if (what.includes('silence') && new Set(ids.filter((i) => i > 1)).size > 1) throw new Error('the model hears words in silence')
}
console.log('the Burmese model works here')
