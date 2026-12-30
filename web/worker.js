// Runs the detector away from the page, so nothing freezes while it works.
// In:  { type: 'load', model, wasm, threshold }  then  { type: 'check', id, image: ImageData }
// Out: { type: 'progress', loaded, total } | { type: 'ready' } | { type: 'result', id, ... } | { type: 'error', id, message }
import * as ort from 'onnxruntime-web/wasm'
import { areas, findCopies } from './copies.js'

const MIN_AREA = 60
let session
let limit = 0.1

async function load({ model, wasm, threshold }) {
  if (threshold !== undefined) limit = threshold
  if (wasm) ort.env.wasm.wasmPaths = wasm
  ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1
  const answer = await fetch(model)
  if (!answer.ok) throw new Error(`The model could not be downloaded (${answer.status}).`)
  const total = Number(answer.headers.get('content-length')) || 0
  const parts = []
  let loaded = 0
  for (const reader = answer.body.getReader(); ; ) {
    const { done, value } = await reader.read()
    if (done) break
    parts.push(value)
    loaded += value.length
    postMessage({ type: 'progress', loaded, total })
  }
  session = await ort.InferenceSession.create(new Uint8Array(await new Blob(parts).arrayBuffer()), { executionProviders: ['wasm'] })
}

async function check({ data, width: w, height: h }) {
  // The model needs sides that divide by 32. The last row and column are repeated to fill up.
  const [W, H] = [Math.ceil(w / 32) * 32, Math.ceil(h / 32) * 32]
  const input = new Float32Array(3 * W * H)
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      const p = (Math.min(y, h - 1) * w + Math.min(x, w - 1)) * 4
      for (let c = 0; c < 3; c++) input[c * W * H + y * W + x] = data[p + c] / 255
    }
  }
  const { score } = await session.run({ page: new ort.Tensor('float32', input, [1, 3, H, W]) })
  const heat = new Float32Array(w * h)
  const mask = new Uint8Array(w * h)
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const v = score.data[y * W + x]
      heat[y * w + x] = v
      mask[y * w + x] = v >= limit ? 1 : 0
    }
  }
  const edits = areas(mask, w, h)
    .filter((a) => a.area >= MIN_AREA)
    .map(({ x0, y0, x1, y1, at }) => ({ box: [x0, y0, x1, y1], score: at.reduce((s, i) => s + heat[i], 0) / at.length }))
    .sort((a, b) => b.score - a.score)
  const copies = findCopies(data, w, h)
  return { suspicious: edits.length + copies.length > 0, edits, copies, heat, width: w, height: h }
}

let loading
self.onmessage = async ({ data }) => {
  try {
    if (data.type === 'load') {
      loading = load(data)
      await loading
      postMessage({ type: 'ready' })
    } else if (data.type === 'check') {
      await loading
      const result = await check(data.image)
      postMessage({ type: 'result', id: data.id, ...result }, [result.heat.buffer])
    }
  } catch (e) {
    postMessage({ type: 'error', id: data.id, message: e instanceof Error ? e.message : String(e) })
  }
}
