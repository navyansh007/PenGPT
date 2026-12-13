// single stroke handwriting font, same as pengpt/font.py
import type { Point } from './api'
import type { Rng } from './rng'

const GLYPH_W = 4
const GLYPH_H = 6
const GAP = 1.4
const SPACE = 3

const GLYPHS: Record<string, string> = {
  A: 'L 0 6 2 0; L 2 0 4 6 | L 0.7 4 3.3 4',
  B: 'L 0 6 0 0 | L 0 0 2.5 0; A 2.5 1.5 1.5 1.5 -90 90; L 2.5 3 0 3 | L 0 3 2.5 3; A 2.5 4.5 1.5 1.5 -90 90; L 2.5 6 0 6',
  C: 'A 2 3 2 3 -40 -320',
  D: 'L 0 0 0 6 | L 0 0 1.5 0; A 1.5 3 2.5 3 -90 90; L 1.5 6 0 6',
  E: 'L 4 0 0 0; L 0 0 0 6; L 0 6 4 6 | L 0 3 3 3',
  F: 'L 4 0 0 0; L 0 0 0 6 | L 0 3 3 3',
  G: 'A 2 3 2 3 -40 -360; L 4 3 2.2 3',
  H: 'L 0 0 0 6 | L 4 0 4 6 | L 0 3 4 3',
  I: 'L 2 0 2 6 | L 1 0 3 0 | L 1 6 3 6',
  J: 'L 4 0 4 4.5; A 2 4.5 2 1.5 0 180',
  K: 'L 0 0 0 6 | L 4 0 0 3.6 | L 1.3 2.5 4 6',
  L: 'L 0 0 0 6; L 0 6 4 6',
  M: 'L 0 6 0 0; L 0 0 2 3.5; L 2 3.5 4 0; L 4 0 4 6',
  N: 'L 0 6 0 0; L 0 0 4 6; L 4 6 4 0',
  O: 'A 2 3 2 3 -90 270',
  P: 'L 0 6 0 0 | L 0 0 2.5 0; A 2.5 1.6 1.5 1.6 -90 90; L 2.5 3.2 0 3.2',
  Q: 'A 2 3 2 3 -90 270 | L 2.6 4.4 4 6.2',
  R: 'L 0 6 0 0 | L 0 0 2.5 0; A 2.5 1.6 1.5 1.6 -90 90; L 2.5 3.2 0 3.2 | L 1.8 3.2 4 6',
  S: 'A 2 1.5 2 1.5 -20 -270; A 2 4.5 2 1.5 -90 160',
  T: 'L 0 0 4 0 | L 2 0 2 6',
  U: 'L 0 0 0 4; A 2 4 2 2 180 0; L 4 4 4 0',
  V: 'L 0 0 2 6; L 2 6 4 0',
  W: 'L 0 0 1 6; L 1 6 2 2; L 2 2 3 6; L 3 6 4 0',
  X: 'L 0 0 4 6 | L 4 0 0 6',
  Y: 'L 0 0 2 3; L 2 3 4 0 | L 2 3 2 6',
  Z: 'L 0 0 4 0; L 4 0 0 6; L 0 6 4 6',
  '0': 'A 2 3 2 3 -90 270 | L 3.2 0.8 0.8 5.2',
  '1': 'L 1 1 2 0; L 2 0 2 6 | L 1 6 3 6',
  '2': 'A 2 1.8 2 1.8 -170 30; L 3.73 2.7 0 6; L 0 6 4 6',
  '3': 'A 2 1.5 2 1.5 -160 90 | A 2 4.5 2 1.5 -90 160',
  '4': 'L 3 6 3 0; L 3 0 0 4; L 0 4 4 4',
  '5': 'L 4 0 0.3 0; L 0.3 0 0.2 3; A 2 4.3 2 1.7 -140 150',
  '6': 'L 3.5 0 0.4 3.6 | A 2 4.3 2 1.7 0 360',
  '7': 'L 0 0 4 0; L 4 0 1.5 6',
  '8': 'A 2 1.5 1.7 1.5 90 450 | A 2 4.5 2 1.5 -90 270',
  '9': 'A 2 1.7 2 1.7 0 360 | L 4 1.7 3.4 6',
  '.': 'A 2 5.8 0.2 0.2 0 360',
  ',': 'L 2.2 5.6 1.6 6.8',
  '!': 'L 2 0 2 4.3 | A 2 5.8 0.2 0.2 0 360',
  '?': 'A 2 1.5 2 1.5 -160 90; L 2 3 2 4.3 | A 2 5.8 0.2 0.2 0 360',
  '-': 'L 1 3 3 3',
  '+': 'L 0.5 3 3.5 3 | L 2 1.5 2 4.5',
  "'": 'L 2 0 2 1.5',
  ':': 'A 2 2 0.2 0.2 0 360 | A 2 5.8 0.2 0.2 0 360',
  '/': 'L 4 0 0 6',
  '&': 'L 4 6 0.6 1.8; A 1.8 1.4 1.2 1.2 150 -30; L 2.8 2.2 0 5; A 1.5 4.8 1.5 1.2 180 60; L 2.2 5.8 4 3.4',
  '<': 'L 4 0.5 0 3; L 0 3 4 5.5',
  '>': 'L 0 0.5 4 3; L 4 3 0 5.5',
}

function line(x0: number, y0: number, x1: number, y1: number): Point[] {
  const n = Math.max(2, Math.floor(Math.hypot(x1 - x0, y1 - y0) * 3) + 2)
  const out: Point[] = []
  for (let i = 0; i < n; i++) {
    const t = i / (n - 1)
    out.push([x0 * (1 - t) + x1 * t, y0 * (1 - t) + y1 * t])
  }
  return out
}

function arc(cx: number, cy: number, rx: number, ry: number, a0: number, a1: number): Point[] {
  const n = Math.max(4, Math.floor((Math.abs(a1 - a0) / 360) * 2 * Math.PI * Math.max(rx, ry) * 3) + 4)
  const out: Point[] = []
  for (let i = 0; i < n; i++) {
    const a = ((a0 + ((a1 - a0) * i) / (n - 1)) * Math.PI) / 180
    out.push([cx + rx * Math.cos(a), cy + ry * Math.sin(a)])
  }
  return out
}

function parseGlyph(spec: string): Point[][] {
  return spec.split('|').map((stroke) =>
    stroke
      .split(';')
      .map((op) => op.trim().split(/\s+/))
      .filter((tok) => tok[0])
      .flatMap((tok) => {
        const v = tok.slice(1).map(Number)
        return tok[0] === 'L' ? line(v[0], v[1], v[2], v[3]) : arc(v[0], v[1], v[2], v[3], v[4], v[5])
      }),
  )
}

const PARSED: Record<string, Point[][]> = Object.fromEntries(
  Object.entries(GLYPHS).map(([ch, spec]) => [ch, parseGlyph(spec)]),
)

// smooth random drift so the letters look hand drawn
function wobble(points: Point[], amount: number, rng: Rng): Point[] {
  const n = points.length
  if (n < 3 || amount <= 0) return points.map((p) => [p[0], p[1]])
  const noise = [0, 1].map(() => {
    let sum = 0
    const walk = Array.from({ length: n }, () => (sum += rng.normal()))
    return walk.map((_, i) => {
      let s = 0
      for (let j = i - 2; j <= i + 2; j++) if (j >= 0 && j < n) s += walk[j]
      return s / 5
    })
  })
  for (const col of noise) {
    const a = col[0]
    const b = col[n - 1]
    for (let i = 0; i < n; i++) col[i] -= a + ((b - a) * i) / (n - 1)
  }
  let span = 0
  for (const col of noise) for (const v of col) span = Math.max(span, Math.abs(v))
  span = span || 1
  return points.map((p, i) => [p[0] + (noise[0][i] / span) * amount, p[1] + (noise[1][i] / span) * amount])
}

export function supported(ch: string): boolean {
  return ch === ' ' || ch.toUpperCase() in PARSED
}

export function textStrokes(text: string, rng: Rng, wobbleAmount = 0.12, slant = 0.12): Point[][] {
  const strokes: Point[][] = []
  let x = 0
  for (const ch of text) {
    if (ch === ' ') {
      x += SPACE
      continue
    }
    const glyph = PARSED[ch.toUpperCase()]
    if (!glyph) continue
    const s = rng.uniform(0.92, 1.06)
    const rot = (rng.normal() * 2.5 * Math.PI) / 180
    const c = Math.cos(rot)
    const sn = Math.sin(rot)
    const dy = rng.normal() * 0.12
    for (const st of glyph) {
      const p: Point[] = st.map(([px, py]) => {
        const ax = px - GLYPH_W / 2
        const ay = py - GLYPH_H
        let nx = (ax * c - ay * sn) * s
        const ny = (ax * sn + ay * c) * s
        nx -= ny * slant
        return [nx + x + GLYPH_W / 2, ny + GLYPH_H + dy]
      })
      strokes.push(wobble(p, wobbleAmount, rng))
    }
    x += GLYPH_W + GAP
  }
  return strokes
}
