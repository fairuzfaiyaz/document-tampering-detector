// Finds text copied from elsewhere on the same page by its paper grain.
// The same steps as tamper/duplicates.py, in plain JavaScript.
export const LIMITS = { corr: 0.35, score: 8, grain: 0.5, pixels: 150, play: 6 }

/** Same rounding as OpenCV's RGB to grey. */
function toGray(rgba, n) {
  const g = new Uint8Array(n)
  for (let i = 0, p = 0; i < n; i++, p += 4) g[i] = (rgba[p] * 9798 + rgba[p + 1] * 19235 + rgba[p + 2] * 3735 + 16384) >> 15
  return g
}

/** Median over a size x size square, edges repeated. A sliding histogram keeps it quick. */
function median(src, w, h, size) {
  const r = size >> 1
  const half = (size * size) >> 1
  const out = new Uint8Array(w * h)
  const hist = new Int32Array(256)
  const cx = (x) => (x < 0 ? 0 : x >= w ? w - 1 : x)
  const cy = (y) => (y < 0 ? 0 : y >= h ? h - 1 : y)
  for (let y = 0; y < h; y++) {
    hist.fill(0)
    for (let j = -r; j <= r; j++) for (let i = -r; i <= r; i++) hist[src[cy(y + j) * w + cx(i)]]++
    let m = 0
    let below = 0 // how many values are darker than m
    for (let x = 0; x < w; x++) {
      if (x) {
        const [gone, come] = [cx(x - r - 1), cx(x + r)]
        for (let j = -r; j <= r; j++) {
          const row = cy(y + j) * w
          const a = src[row + gone]
          const b = src[row + come]
          hist[a]--
          hist[b]++
          if (a < m) below--
          if (b < m) below++
        }
      }
      while (below > half) below -= hist[--m]
      while (below + hist[m] <= half) below += hist[m++]
      out[y * w + x] = m
    }
  }
  return out
}

/** Box average with mirrored edges, like cv2.blur. */
function blur(src, w, h, size) {
  const r = size >> 1
  const mirror = (i, n) => (i < 0 ? -i : i >= n ? 2 * n - 2 - i : i)
  const mid = new Float64Array(w * h)
  const out = new Float32Array(w * h)
  for (let y = 0; y < h; y++) {
    let s = 0
    for (let i = -r; i <= r; i++) s += src[y * w + mirror(i, w)]
    for (let x = 0; x < w; x++) {
      mid[y * w + x] = s
      s += src[y * w + mirror(x + r + 1, w)] - src[y * w + mirror(x - r, w)]
    }
  }
  for (let x = 0; x < w; x++) {
    let s = 0
    for (let i = -r; i <= r; i++) s += mid[mirror(i, h) * w + x]
    for (let y = 0; y < h; y++) {
      out[y * w + x] = s / (size * size)
      s += mid[mirror(y + r + 1, h) * w + x] - mid[mirror(y - r, h) * w + x]
    }
  }
  return out
}

/** Grow (or shrink, with grow = false) a 0/1 mask by a rectangle. Outside the page never counts. */
function spread(src, w, h, kw, kh, grow = true) {
  const pass = (from, len, lines, step, jump, r) => {
    const to = new Uint8Array(from.length)
    for (let l = 0; l < lines; l++) {
      for (let i = 0; i < len; i++) {
        let v = grow ? 0 : 1
        for (let k = Math.max(0, i - r); k <= Math.min(len - 1, i + r); k++) {
          const s = from[l * jump + k * step]
          if (grow ? s : !s) {
            v = grow ? 1 : 0
            break
          }
        }
        to[l * jump + i * step] = v
      }
    }
    return to
  }
  return pass(pass(src, w, h, 1, w, kw >> 1), h, w, w, 1, kh >> 1)
}

/** Joined areas of a mask (corners count) as { x0, y0, x1, y1, area, at }, where `at` lists the pixels. */
export function areas(mask, w, h) {
  const seen = new Uint8Array(w * h)
  const found = []
  for (let start = 0; start < mask.length; start++) {
    if (!mask[start] || seen[start]) continue
    const at = [start]
    seen[start] = 1
    let [x0, y0, x1, y1] = [w, h, 0, 0]
    for (let n = 0; n < at.length; n++) {
      const x = at[n] % w
      const y = (at[n] - x) / w
      if (x < x0) x0 = x
      if (x >= x1) x1 = x + 1
      if (y < y0) y0 = y
      if (y >= y1) y1 = y + 1
      for (let j = Math.max(0, y - 1); j <= Math.min(h - 1, y + 1); j++) {
        for (let i = Math.max(0, x - 1); i <= Math.min(w - 1, x + 1); i++) {
          const q = j * w + i
          if (mask[q] && !seen[q]) {
            seen[q] = 1
            at.push(q)
          }
        }
      }
    }
    found.push({ x0, y0, x1, y1, area: at.length, at })
  }
  return found
}

/** Paper texture with ink and lines removed. */
function grainOf(gray, w, h) {
  const n = w * h
  const paper = median(gray, w, h, 31)
  const ink = new Uint8Array(n)
  for (let i = 0; i < n; i++) ink[i] = Math.abs(gray[i] - paper[i]) > 28 ? 1 : 0
  const near = spread(ink, w, h, 5, 5)
  const flatten = (keep) => {
    const kept = new Float32Array(n)
    for (let i = 0; i < n; i++) kept[i] = keep[i] ? gray[i] : 0
    const [sum, count] = [blur(kept, w, h, 9), blur(keep, w, h, 9)]
    const out = new Float32Array(n)
    for (let i = 0; i < n; i++) if (keep[i]) out[i] = gray[i] - sum[i] / Math.max(count[i], 1e-3)
    return out
  }
  const keep = near.map((v) => (v ? 0 : 1))
  const first = flatten(keep)
  const sizes = first.filter((_, i) => keep[i]).map(Math.abs).sort()
  if (!sizes.length) return null
  const m = sizes.length >> 1
  const sigma = 1.4826 * (sizes.length % 2 ? sizes[m] : (sizes[m - 1] + sizes[m]) / 2)
  if (sigma < LIMITS.grain) return null
  // Faint lines and page edges are structure, not grain.
  const soft = blur(first, w, h, 3)
  const odd = spread(soft.map((v) => (Math.abs(v) > Math.max(3 * sigma, 2) ? 1 : 0)), w, h, 5, 5)
  for (let i = 0; i < n; i++) if (odd[i]) keep[i] = 0
  const grain = flatten(keep)
  for (let i = 0; i < n; i++) grain[i] = Math.max(-3, Math.min(3, grain[i] / sigma))
  return { grain, keep, ink }
}

const touch = (a, b) => Math.min(a[2], b[2]) > Math.max(a[0], b[0]) && Math.min(a[3], b[3]) > Math.max(a[1], b[1])

/** Pairs of boxes [x0, y0, x1, y1] with the same grain: [{ a, b, match, score }], strongest first. */
export function findCopies(rgba, w, h) {
  const found = grainOf(toGray(rgba, w * h), w, h)
  if (!found) return []
  const { grain, keep, ink } = found
  const joined = spread(spread(ink, w, h, 15, 3), w, h, 15, 3, false)
  const paperIn = ([x0, y0, x1, y1]) => {
    let s = 0
    for (let y = y0; y < y1; y++) for (let x = x0; x < x1; x++) s += keep[y * w + x]
    return s
  }
  const boxes = []
  for (const { x0, y0, x1, y1 } of areas(joined, w, h)) {
    if (x1 - x0 < 14 || x1 - x0 > 330 || y1 - y0 < 8 || y1 - y0 > 80) continue
    const box = [Math.max(0, x0 - 1), Math.max(0, y0 - 1), Math.min(w, x1 + 1), Math.min(h, y1 + 1)]
    const paper = paperIn(box)
    if (paper >= LIMITS.pixels) boxes.push({ box, paper })
  }
  const { play } = LIMITS
  const out = []
  boxes.forEach(({ box: a, paper }, i) => {
    const [tw, th] = [a[2] - a[0], a[3] - a[1]]
    boxes.forEach(({ box: b }, j) => {
      if (i === j || Math.abs(b[3] - b[1] - th) > play || tw > b[2] - b[0] + play) return
      for (const left of new Set([b[0], b[2] - tw])) {
        let best = null
        for (let y0 = Math.max(0, b[1] - play); y0 <= Math.min(h - th, b[1] + play); y0++) {
          for (let x0 = Math.max(0, left - play); x0 <= Math.min(w - tw, left + play); x0++) {
            let [n, sum, aa, bb] = [0, 0, 0, 0]
            for (let y = 0; y < th; y++) {
              let p = (a[1] + y) * w + a[0]
              let q = (y0 + y) * w + x0
              for (const end = p + tw; p < end; p++, q++) {
                if (!keep[p] || !keep[q]) continue
                n++
                sum += grain[p] * grain[q]
                aa += grain[p] * grain[p]
                bb += grain[q] * grain[q]
              }
            }
            const match = sum / Math.sqrt(Math.max(aa * bb, 1))
            const score = match * Math.sqrt(n)
            if (n >= 0.5 * paper && match >= LIMITS.corr && score >= LIMITS.score && score > (best?.score ?? 0)) best = { a, b: [x0, y0, x0 + tw, y0 + th], match, score }
          }
        }
        if (best && !touch(best.a, best.b)) out.push(best)
      }
    })
  })
  // Copy and source find each other; report each pair once.
  const pairs = []
  for (const d of out.sort((p, q) => q.score - p.score)) {
    if (!pairs.some((p) => (touch(d.a, p.b) && touch(d.b, p.a)) || (touch(d.a, p.a) && touch(d.b, p.b)))) pairs.push(d)
  }
  return pairs
}
