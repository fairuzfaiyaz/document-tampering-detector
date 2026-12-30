// The part a page talks to. See HANDOFF.md for an example.

/** Longer sides are scaled down to this, so a phone photo doesn't take a minute. */
export const MAX_SIDE = 1600
export const MAX_BYTES = 15e6

/** Read a File, Blob or image address into pixels, on white paper if it is see-through. */
export async function readImage(source) {
  let blob = source
  if (typeof source === 'string') {
    const answer = await fetch(source)
    if (!answer.ok) throw new Error('The picture could not be loaded.')
    blob = await answer.blob()
  }
  if (blob.size > MAX_BYTES) throw new Error('This picture is larger than 15 MB.')
  let bitmap
  try {
    bitmap = await createImageBitmap(blob, { colorSpaceConversion: 'none' })
  } catch {
    throw new Error('This file is not a picture the browser can open. Use a PNG, JPG or WebP.')
  }
  const k = Math.min(1, MAX_SIDE / Math.max(bitmap.width, bitmap.height))
  const canvas = document.createElement('canvas')
  canvas.width = Math.max(64, Math.round(bitmap.width * k))
  canvas.height = Math.max(64, Math.round(bitmap.height * k))
  const g = canvas.getContext('2d', { willReadFrequently: true })
  g.fillStyle = '#fff'
  g.fillRect(0, 0, canvas.width, canvas.height)
  g.imageSmoothingQuality = 'high'
  g.drawImage(bitmap, 0, 0, bitmap.width * k, bitmap.height * k)
  bitmap.close()
  return { image: g.getImageData(0, 0, canvas.width, canvas.height), scaled: k < 1 }
}

/** `worker` is a module Worker made from worker.js. */
export function createDetector(worker, { model, wasm, threshold, onProgress } = {}) {
  const waiting = new Map()
  let id = 0
  const failAll = (error) => {
    for (const w of waiting.values()) w.reject(error)
    waiting.clear()
  }
  const ready = new Promise((resolve, reject) => {
    worker.onmessage = ({ data }) => {
      if (data.type === 'progress') onProgress?.(data.loaded, data.total)
      else if (data.type === 'ready') resolve()
      else if (data.type === 'result') {
        waiting.get(data.id)?.resolve(data)
        waiting.delete(data.id)
      } else if (data.type === 'error') {
        const error = new Error(data.message)
        if (data.id === undefined) reject(error)
        waiting.get(data.id)?.reject(error)
        waiting.delete(data.id)
      }
    }
    worker.onerror = () => {
      const error = new Error('The detector could not start.')
      reject(error)
      failAll(error)
    }
  })
  ready.catch(() => {})
  worker.postMessage({ type: 'load', model, wasm, threshold })
  return {
    ready,
    /** Resolves to { suspicious, edits, copies, heat, width, height, image, scaled }. */
    async check(source) {
      const { image, scaled } = await readImage(source)
      await ready
      const result = await new Promise((resolve, reject) => {
        waiting.set(++id, { resolve, reject })
        worker.postMessage({ type: 'check', id, image })
      })
      return { ...result, image, scaled }
    },
    stop() {
      worker.terminate()
      failAll(new Error('Stopped.'))
    },
  }
}

/** Paint the page with its heat map and boxes: red for edits, blue for copied pairs. */
export function paintResult(canvas, { image, heat, edits, copies, width, height }, { showHeat = true, showBoxes = true } = {}) {
  canvas.width = width
  canvas.height = height
  const g = canvas.getContext('2d')
  const shown = new ImageData(new Uint8ClampedArray(image.data), width, height)
  if (showHeat) {
    for (let i = 0, p = 0; i < heat.length; i++, p += 4) {
      const k = heat[i] * 0.45
      shown.data[p] += (255 - shown.data[p]) * k
      shown.data[p + 1] += (120 - shown.data[p + 1]) * k
      shown.data[p + 2] += (20 - shown.data[p + 2]) * k
    }
  }
  g.putImageData(shown, 0, 0)
  if (!showBoxes) return
  g.lineWidth = Math.max(2, width / 400)
  const frame = ([x0, y0, x1, y1], color) => {
    g.strokeStyle = color
    g.strokeRect(x0 - 4, y0 - 4, x1 - x0 + 8, y1 - y0 + 8)
  }
  for (const e of edits) frame(e.box, '#dc1e1e')
  for (const c of copies) [c.a, c.b].forEach((b) => frame(b, '#1e5ae6'))
}
