import { readFileSync } from 'node:fs'
import { cpus } from 'node:os'
import { join } from 'node:path'
import { NaraDecoder, NaraLM, naraChunks, normalize, topRows } from './naraDecoder'

/**
 * Meet Note: Nara SAR (YeeNyunn/nara-sar) in a utility process of its own (naraProcess.ts starts it). argv[2]: the
 * model's folder (acoustic.onnx, sar.json, language.lm). Each message is 16 kHz mono samples; the answer is the text.
 */
export type NaraRequest = { id: number; samples: Float32Array }
export type NaraAnswer = { id: number; text: string } | { id: number; error: string } | { ready: true } | { failed: string }

const THREADS = Math.max(1, Math.min(4, Math.floor(cpus().length / 2)))
const VOCAB = 9865
const send = (a: NaraAnswer) => process.parentPort.postMessage(a)

async function main() {
  const dir = process.argv[2]
  let session: import('onnxruntime-node').InferenceSession
  let Tensor: typeof import('onnxruntime-node').Tensor
  let decoder: NaraDecoder
  try {
    const meta = JSON.parse(readFileSync(join(dir, 'sar.json'), 'utf8')) as { id2char: Record<string, string>; vocabSize: number; beam: number; alpha: number }
    if (meta.vocabSize !== VOCAB || meta.beam !== 16 || meta.alpha !== 0.6) throw new Error('not the Nara SAR model this app knows')
    decoder = new NaraDecoder(new Map(Object.entries(meta.id2char).map(([k, v]) => [Number(k), v])), new NaraLM(readFileSync(join(dir, 'language.lm'))))
    const ort = await import('onnxruntime-node')
    Tensor = ort.Tensor
    session = await ort.InferenceSession.create(join(dir, 'acoustic.onnx'), { intraOpNumThreads: THREADS, interOpNumThreads: 1, executionProviders: ['cpu'] })
  } catch (e) {
    send({ failed: e instanceof Error ? e.message : String(e) })
    return
  }
  let queue = Promise.resolve()
  process.parentPort.on('message', ({ data }: { data: NaraRequest }) => {
    queue = queue.then(async () => {
      try {
        const samples = data.samples instanceof Float32Array ? data.samples : new Float32Array(data.samples)
        const parts: string[] = []
        for (const [start, end] of naraChunks(samples.length, samples)) {
          const values = normalize(samples.subarray(start, end))
          if (end - start < 4000 || !values.some((v) => Math.abs(v) > 1e-5)) continue
          const out = await session.run({ audio: new Tensor('float32', values, [1, values.length]) })
          const logits = out.logits.data as Float32Array, frames = out.logits.dims[1]
          const text = decoder.decode(topRows(logits, frames, VOCAB)).trim()
          if (text) parts.push(text)
        }
        send({ id: data.id, text: parts.join(' ') })
      } catch (e) {
        send({ id: data.id, error: e instanceof Error ? e.message : String(e) })
      }
    })
  })
  send({ ready: true })
}

void main()
