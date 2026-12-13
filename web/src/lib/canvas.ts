// lays out the drawn things on the page, same as pengpt/canvas.py
import type { Point } from './api'

const CELL = 220
const TEXT_H = 70
const PAD = 24
const PER_ROW = 4

export interface Item {
  id: number
  kind: 'sketch' | 'text'
  label: string
  strokes: Point[][]
  size: number
}

function bounds(strokes: Point[][]) {
  let x0 = Infinity
  let y0 = Infinity
  let x1 = -Infinity
  let y1 = -Infinity
  for (const s of strokes)
    for (const [x, y] of s) {
      x0 = Math.min(x0, x)
      y0 = Math.min(y0, y)
      x1 = Math.max(x1, x)
      y1 = Math.max(y1, y)
    }
  return { x0, y0, w: Math.max(x1 - x0, 1e-6), h: Math.max(y1 - y0, 1e-6) }
}

function textWidth(it: Item): number {
  if (!it.strokes.length) return 0
  const b = bounds(it.strokes)
  return (b.w / b.h) * (TEXT_H * it.size - 16)
}

function fit(strokes: Point[][], x: number, y: number, w: number, h: number): Point[][] {
  if (!strokes.length) return []
  const b = bounds(strokes)
  const s = Math.min(w / b.w, h / b.h)
  const ox = x + (w - b.w * s) / 2
  const oy = y + (h - b.h * s) / 2
  return strokes.map((st) =>
    st.map(([px, py]) => [Math.round(((px - b.x0) * s + ox) * 10) / 10, Math.round(((py - b.y0) * s + oy) * 10) / 10]),
  )
}

export function layout(items: Item[]) {
  const sketches = items.filter((it) => it.kind === 'sketch')
  const texts = items.filter((it) => it.kind === 'text')
  const rows: Item[][] = []
  for (let i = 0; i < sketches.length; i += PER_ROW) rows.push(sketches.slice(i, i + PER_ROW))
  const rowW = rows.map((r) => r.reduce((a, it) => a + CELL * it.size, 0))
  const textW = texts.map(textWidth)
  const width = Math.floor(Math.max(...rowW, ...textW, CELL) + 2 * PAD)
  const placed = new Map<number, Point[][]>()
  let y = PAD
  rows.forEach((r, i) => {
    const h = Math.max(...r.map((it) => CELL * it.size))
    let x = (width - rowW[i]) / 2
    for (const it of r) {
      const box = CELL * it.size
      placed.set(it.id, fit(it.strokes, x + 8, y + (h - box) / 2 + 8, box - 16, box - 16))
      x += box
    }
    y += h
  })
  texts.forEach((it, i) => {
    const th = TEXT_H * it.size
    placed.set(it.id, fit(it.strokes, (width - textW[i]) / 2, y + 8, textW[i], th - 16))
    y += th
  })
  return {
    width,
    height: Math.floor(y + PAD),
    items: items.map((it) => ({ id: it.id, kind: it.kind, label: it.label, strokes: placed.get(it.id) ?? [] })),
  }
}
