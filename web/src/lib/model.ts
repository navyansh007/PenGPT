// runs the lstm and the classifier in the browser with onnxruntime-web
import * as ort from 'onnxruntime-web/wasm'
import wasmUrl from 'onnxruntime-web/ort-wasm-simd-threaded.wasm?url'
import mjsUrl from 'onnxruntime-web/ort-wasm-simd-threaded.mjs?url'
import type { Point } from './api'
import type { Rng } from './rng'

interface Meta {
  categories: string[]
  scale: number
  max_len: number
  n_mix: number
  layers: number
  hidden: number
  classifier_categories: string[]
}

const SIZE = 64

export class Model {
  meta!: Meta
  private start!: ort.InferenceSession
  private step!: ort.InferenceSession
  private clf!: ort.InferenceSession
  temperature = 0.25

  async load(base: string) {
    ort.env.wasm.wasmPaths = { wasm: wasmUrl, mjs: mjsUrl }
    ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1
    const open = (name: string) => ort.InferenceSession.create(`${base}models/${name}.onnx`)
    this.meta = await (await fetch(`${base}models/meta.json`)).json()
    ;[this.start, this.step, this.clf] = await Promise.all([open('start'), open('step'), open('classifier')])
  }

  // draws every category `tries` times in one batch and keeps the best try of each
  async draw(categories: string[], rng: Rng, tries = 8): Promise<Point[][][]> {
    if (!categories.length) return []
    const idx = categories.flatMap((c) => Array(tries).fill(this.meta.categories.indexOf(c)))
    const drawings = await this.sample(idx, rng)
    const probs = await this.classify(drawings)
    const C = this.meta.classifier_categories.length
    return categories.map((cat, k) => {
      const col = this.meta.classifier_categories.indexOf(cat)
      let best = 0
      let bestScore = Infinity
      for (let t = 0; t < tries; t++) {
        const i = k * tries + t
        let score = scribbleScore(drawings[i])
        score = Number.isFinite(score) ? -probs[i * C + col] + 0.5 * Math.max(score - 0.2, 0) : 1e9
        if (drawings[i].reduce((a, s) => a + s.length, 0) >= this.meta.max_len) score += 1
        if (score < bestScore) {
          bestScore = score
          best = i
        }
      }
      return drawings[best]
    })
  }

  private async sample(idx: number[], rng: Rng): Promise<Point[][][]> {
    const { n_mix: M, max_len, scale } = this.meta
    const n = idx.length
    const temp = this.temperature
    const cls = new ort.Tensor('int64', BigInt64Array.from(idx.map(BigInt)), [n])
    let { h, c } = await this.start.run({ cls })
    let x = new Float32Array(n * 5)
    for (let i = 0; i < n; i++) x[i * 5 + 2] = 1
    const steps: [number, number, number][][] = Array.from({ length: n }, () => [])
    const alive = new Array(n).fill(true)
    for (let t = 0; t < max_len && alive.some(Boolean); t++) {
      const out = await this.step.run({ x: new ort.Tensor('float32', x, [n, 5]), cls, h, c })
      h = out.h_out
      c = out.c_out
      const y = out.y.data as Float32Array
      const W = 6 * M + 3
      x = new Float32Array(n * 5)
      for (let i = 0; i < n; i++) {
        const o = i * W
        let mx = -Infinity
        for (let j = 0; j < M; j++) mx = Math.max(mx, y[o + j] / temp)
        const p = Array.from({ length: M }, (_, j) => Math.exp(y[o + j] / temp - mx))
        const k = pick(p, rng)
        const sx = Math.exp(clamp(y[o + 3 * M + k], -6, 3)) * Math.sqrt(temp)
        const sy = Math.exp(clamp(y[o + 4 * M + k], -6, 3)) * Math.sqrt(temp)
        const rho = Math.tanh(y[o + 5 * M + k]) * 0.95
        const z1 = rng.normal()
        const z2 = rng.normal()
        const dx = y[o + M + k] + sx * z1
        const dy = y[o + 2 * M + k] + sy * (rho * z1 + Math.sqrt(1 - rho * rho) * z2)
        const pm = Math.max(y[o + 6 * M], y[o + 6 * M + 1], y[o + 6 * M + 2])
        const pen = pick([0, 1, 2].map((j) => Math.exp(y[o + 6 * M + j] - pm)), rng)
        if (alive[i]) {
          if (pen === 2) alive[i] = false
          else steps[i].push([dx, dy, pen])
        }
        x[i * 5] = dx
        x[i * 5 + 1] = dy
        x[i * 5 + 2 + Math.min(pen, 1)] = 1
      }
    }
    return steps.map((s) => toStrokes(s, scale))
  }

  private async classify(drawings: Point[][][]): Promise<Float32Array> {
    const n = drawings.length
    const img = new Float32Array(n * SIZE * SIZE)
    drawings.forEach((d, i) => rasterize(d, img.subarray(i * SIZE * SIZE, (i + 1) * SIZE * SIZE)))
    const out = await this.clf.run({ img: new ort.Tensor('float32', img, [n, 1, SIZE, SIZE]) })
    return out.probs.data as Float32Array
  }
}

function clamp(v: number, lo: number, hi: number) {
  return Math.min(Math.max(v, lo), hi)
}

function pick(weights: number[], rng: Rng): number {
  const total = weights.reduce((a, b) => a + b, 0)
  let r = rng.random() * total
  for (let i = 0; i < weights.length; i++) {
    r -= weights[i]
    if (r < 0) return i
  }
  return weights.length - 1
}

function toStrokes(steps: [number, number, number][], scale: number): Point[][] {
  const strokes: Point[][] = []
  let cur: Point[] = []
  let x = 0
  let y = 0
  for (const [dx, dy, lift] of steps) {
    x += dx * scale
    y += dy * scale
    cur.push([x, y])
    if (lift === 1) {
      strokes.push(cur)
      cur = []
    }
  }
  if (cur.length) strokes.push(cur)
  return strokes
}

// draws strokes into a 64x64 image close to how PIL drew them for training
function rasterize(strokes: Point[][], out: Float32Array) {
  const pts = strokes.flat()
  if (!pts.length) return
  const xs = pts.map((p) => p[0])
  const ys = pts.map((p) => p[1])
  const lo = [Math.min(...xs), Math.min(...ys)]
  const span = [Math.max(Math.max(...xs) - lo[0], 1e-6), Math.max(Math.max(...ys) - lo[1], 1e-6)]
  const inner = SIZE - 2 * 4 - 1
  const s = inner / Math.max(span[0], span[1])
  const off = [4 + (inner - span[0] * s) / 2, 4 + (inner - span[1] * s) / 2]
  const r = 0.75
  for (const st of strokes) {
    const p = st.map(([x, y]) => [Math.floor((x - lo[0]) * s + off[0]), Math.floor((y - lo[1]) * s + off[1])])
    if (p.length === 1) {
      out[p[0][1] * SIZE + p[0][0]] = 1
      continue
    }
    for (let i = 1; i < p.length; i++) {
      const ax = p[i - 1][0] + 0.5
      const ay = p[i - 1][1] + 0.5
      const dx = p[i][0] + 0.5 - ax
      const dy = p[i][1] + 0.5 - ay
      const len2 = Math.max(dx * dx + dy * dy, 1e-9)
      for (let y = Math.max(0, Math.floor(Math.min(ay, ay + dy) - 1)); y <= Math.min(SIZE - 1, Math.ceil(Math.max(ay, ay + dy) + 1)); y++)
        for (let x = Math.max(0, Math.floor(Math.min(ax, ax + dx) - 1)); x <= Math.min(SIZE - 1, Math.ceil(Math.max(ax, ax + dx) + 1)); x++) {
          const t = Math.min(Math.max(((x - ax) * dx + (y - ay) * dy) / len2, 0), 1)
          if (Math.hypot(x - ax - t * dx, y - ay - t * dy) <= r) out[y * SIZE + x] = 1
        }
    }
  }
}

// how much of the drawing is bunched up in one spot (scribbles score high)
function scribbleScore(strokes: Point[][], grid = 6): number {
  strokes = strokes.filter((s) => s.length >= 2)
  if (!strokes.length) return Infinity
  const pts = strokes.flat()
  const xs = pts.map((p) => p[0])
  const ys = pts.map((p) => p[1])
  const lo = [Math.min(...xs), Math.min(...ys)]
  const size = Math.max(Math.max(...xs) - lo[0], Math.max(...ys) - lo[1])
  if (size < 20) return Infinity
  const step = size / 60
  const counts = new Map<number, number>()
  let total = 0
  for (const s of strokes) {
    let carry = 0
    for (let i = 1; i < s.length; i++) {
      const [ax, ay] = s[i - 1]
      const [bx, by] = s[i]
      const len = Math.hypot(bx - ax, by - ay)
      let t = carry
      while (t <= len) {
        const f = len ? t / len : 0
        const cx = Math.min(Math.floor(((ax + (bx - ax) * f - lo[0]) / size) * grid), grid - 1)
        const cy = Math.min(Math.floor(((ay + (by - ay) * f - lo[1]) / size) * grid), grid - 1)
        counts.set(cx * grid + cy, (counts.get(cx * grid + cy) ?? 0) + 1)
        total++
        t += step
      }
      carry = t - len
    }
  }
  return total ? Math.max(...counts.values()) / total : Infinity
}
