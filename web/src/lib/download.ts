import type { Drawing, Point } from './api'

/** Builds an SVG path for one stroke; single points become a dot. */
export function strokePath(points: Point[]): string {
  if (points.length === 0) return ''
  const [x0, y0] = points[0]
  if (points.length === 1) return `M${x0} ${y0}l0.01 0`
  return `M${x0} ${y0}` + points.slice(1).map(([x, y]) => `L${x} ${y}`).join('')
}

/** Renders the drawing to a standalone SVG string on a white background. */
export function drawingToSvg(drawing: Drawing, strokeWidth = 3): string {
  const paths = drawing.items
    .flatMap((item) => item.strokes)
    .map((s) => `<path d="${strokePath(s)}"/>`)
    .join('')
  return (
    `<svg xmlns="http://www.w3.org/2000/svg" width="${drawing.width}" height="${drawing.height}" ` +
    `viewBox="0 0 ${drawing.width} ${drawing.height}">` +
    `<rect width="100%" height="100%" fill="#fff"/>` +
    `<g fill="none" stroke="#0e0e0e" stroke-width="${strokeWidth}" stroke-linecap="round" stroke-linejoin="round">` +
    `${paths}</g></svg>`
  )
}

/** Downloads the drawing as a PNG at twice its layout size. */
export async function downloadPng(drawing: Drawing, filename = 'pengpt-drawing.png'): Promise<void> {
  const scale = 2
  const url = URL.createObjectURL(new Blob([drawingToSvg(drawing)], { type: 'image/svg+xml' }))
  try {
    const img = new Image()
    await new Promise<void>((resolve, reject) => {
      img.onload = () => resolve()
      img.onerror = () => reject(new Error('Could not render the drawing'))
      img.src = url
    })
    const canvas = document.createElement('canvas')
    canvas.width = drawing.width * scale
    canvas.height = drawing.height * scale
    const ctx = canvas.getContext('2d')
    if (!ctx) throw new Error('Canvas is not supported')
    ctx.drawImage(img, 0, 0, canvas.width, canvas.height)
    const blob = await new Promise<Blob | null>((resolve) => canvas.toBlob(resolve, 'image/png'))
    if (!blob) throw new Error('Could not create the PNG')
    const link = document.createElement('a')
    link.href = URL.createObjectURL(blob)
    link.download = filename
    link.click()
    setTimeout(() => URL.revokeObjectURL(link.href), 1000)
  } finally {
    URL.revokeObjectURL(url)
  }
}
