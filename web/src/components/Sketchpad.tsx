import { useEffect, useLayoutEffect, useRef, useState } from 'react'
import type { Drawing } from '../lib/api'
import { strokePath } from '../lib/download'

interface Props {
  drawing: Drawing
  figure: number
  busy: boolean
}

const PEN_PX = 2.4
const STROKE_PAUSE_MS = 70
const MAX_ANIMATION_MS = 7000

/** Shows the drawing as SVG and animates newly added strokes like a moving pen. */
export function Sketchpad({ drawing, figure, busy }: Props) {
  const svgRef = useRef<SVGSVGElement>(null)
  const dotRef = useRef<SVGCircleElement>(null)
  const seen = useRef<Set<number>>(new Set())
  const [scale, setScale] = useState(1)
  const [animating, setAnimating] = useState(false)

  useEffect(() => {
    const svg = svgRef.current
    if (!svg) return
    const observer = new ResizeObserver(() => {
      const box = svg.getBoundingClientRect()
      if (box.width && box.height) {
        setScale(Math.max(drawing.width / box.width, drawing.height / box.height))
      }
    })
    observer.observe(svg)
    return () => observer.disconnect()
  }, [drawing.width, drawing.height])

  useLayoutEffect(() => {
    const before = seen.current
    seen.current = new Set(drawing.items.map((it) => it.id))
    const svg = svgRef.current
    const dot = dotRef.current
    if (!svg || !dot) return
    const paths = Array.from(svg.querySelectorAll<SVGPathElement>('path[data-item]')).filter(
      (p) => !before.has(Number(p.dataset.item)),
    )
    const reduce = window.matchMedia('(prefers-reduced-motion: reduce)').matches
    if (!paths.length || reduce) return

    const lengths = paths.map((p) => p.getTotalLength())
    paths.forEach((p, i) => {
      p.style.strokeDasharray = `${lengths[i] + 1}`
      p.style.strokeDashoffset = `${lengths[i] + 1}`
    })
    const total = lengths.reduce((a, b) => a + b, 0)
    const speed = Math.max(0.9, total / MAX_ANIMATION_MS)
    let index = 0
    let start = performance.now()
    let frame = 0
    setAnimating(true)

    const tick = (now: number) => {
      while (index < paths.length) {
        const len = lengths[index]
        const t = Math.min(Math.max((now - start) / Math.max(len / speed, 16), 0), 1)
        const path = paths[index]
        path.style.strokeDashoffset = `${(len + 1) * (1 - t)}`
        const pt = path.getPointAtLength(len * t)
        dot.setAttribute('cx', `${pt.x}`)
        dot.setAttribute('cy', `${pt.y}`)
        dot.style.opacity = '1'
        if (t < 1) break
        path.style.strokeDasharray = ''
        path.style.strokeDashoffset = ''
        index += 1
        start = now + STROKE_PAUSE_MS
      }
      if (index < paths.length) {
        frame = requestAnimationFrame(tick)
      } else {
        dot.style.opacity = '0'
        setAnimating(false)
      }
    }
    frame = requestAnimationFrame(tick)

    return () => {
      cancelAnimationFrame(frame)
      paths.forEach((p) => {
        p.style.strokeDasharray = ''
        p.style.strokeDashoffset = ''
      })
      dot.style.opacity = '0'
      setAnimating(false)
    }
  }, [drawing])

  const empty = drawing.items.length === 0
  const objects = drawing.items.length

  return (
    <figure className="sketchpad" aria-busy={busy || animating}>
      <div className="sketchpad__frame">
        <span className="sketchpad__corner sketchpad__corner--tl">Fig. {String(figure).padStart(2, '0')}</span>
        <span className="sketchpad__corner sketchpad__corner--tr">
          {busy ? 'Drawing…' : animating ? 'Pen down' : 'Ready'}
          <i className={`status-dot${busy || animating ? ' status-dot--live' : ''}`} />
        </span>
        <span className="sketchpad__corner sketchpad__corner--bl">
          {objects} {objects === 1 ? 'object' : 'objects'}
        </span>
        <span className="sketchpad__corner sketchpad__corner--br">
          {drawing.width} × {drawing.height}
        </span>
        {empty && (
          <div className="sketchpad__empty">
            <p>Nothing drawn yet.</p>
            <p className="sketchpad__hint">Ask for a subject on the left, or pick one from the index below.</p>
          </div>
        )}
        <svg
          ref={svgRef}
          className="sketchpad__svg"
          viewBox={`0 0 ${drawing.width} ${drawing.height}`}
          preserveAspectRatio="xMidYMid meet"
          role="img"
          aria-label={empty ? 'Empty canvas' : `Drawing of ${drawing.items.map((it) => it.label).join(', ')}`}
        >
          <g
            fill="none"
            stroke="currentColor"
            strokeWidth={PEN_PX * scale}
            strokeLinecap="round"
            strokeLinejoin="round"
          >
            {drawing.items.map((item) => (
              <g key={item.id}>
                <title>{item.label}</title>
                {item.strokes.map((s, i) => (
                  <path key={i} d={strokePath(s)} data-item={item.id} />
                ))}
              </g>
            ))}
          </g>
          <circle ref={dotRef} className="sketchpad__pen" r={5 * scale} cx={0} cy={0} />
        </svg>
      </div>
      <figcaption className="sketchpad__caption">
        <span className="label">Fig. {String(figure).padStart(2, '0')}</span>
        <span>{empty ? 'Blank sheet' : drawing.items.map((it) => (it.kind === 'text' ? `“${it.label}”` : it.label)).join(', ')}</span>
      </figcaption>
    </figure>
  )
}
