import { cpus } from 'node:os'

/**
 * The Burmese speech model in a utility process of its own (burmeseProcess.ts starts it): onnxruntime keeps its native
 * libraries out of the app's own process, and a crash here costs one chunk, which whisper then reads.
 * argv[2]: the model (myanmar_asr.onnx). Each message is 16 kHz mono samples; the answer is the best token per frame.
 */
export type BurmeseRequest = { id: number; samples: Float32Array }
export type BurmeseAnswer = { id: number; ids: Int32Array } | { id: number; error: string } | { ready: true } | { failed: string }

// half the cores, at most 4: whisper and the notes model may be busy on the rest
const THREADS = Math.max(1, Math.min(4, Math.floor(cpus().length / 2)))

const send = (a: BurmeseAnswer) => process.parentPort.postMessage(a)

async function main() {
  const model = process.argv[2]
  let session: import('onnxruntime-node').InferenceSession
  let Tensor: typeof import('onnxruntime-node').Tensor
  try {
    const ort = await import('onnxruntime-node')
    Tensor = ort.Tensor
    session = await ort.InferenceSession.create(model, { intraOpNumThreads: THREADS, interOpNumThreads: 1, executionProviders: ['cpu'] })
  } catch (e) {
    send({ failed: e instanceof Error ? e.message : String(e) })
    return
  }
  // one request at a time: onnxruntime would run them side by side on the same threads anyway
  let queue = Promise.resolve()
  process.parentPort.on('message', ({ data }: { data: BurmeseRequest }) => {
    queue = queue.then(async () => {
      try {
        const samples = data.samples instanceof Float32Array ? data.samples : new Float32Array(data.samples)
        const out = await session.run({ audio: new Tensor('float32', samples, [1, samples.length]) })
        const raw = out.ids.data as BigInt64Array | Int32Array
        send({ id: data.id, ids: Int32Array.from(raw, Number) })
      } catch (e) {
        send({ id: data.id, error: e instanceof Error ? e.message : String(e) })
      }
    })
  })
  send({ ready: true })
}

void main()
