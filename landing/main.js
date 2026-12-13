const SVG_NS = 'http://www.w3.org/2000/svg'
const SUBJECTS = [
  'line', 'circle', 'square', 'triangle', 'hexagon', 'star', 'diamond', 'zigzag', 'squiggle',
  'cat', 'dog', 'fish', 'bird', 'butterfly', 'house', 'tree', 'flower', 'sun', 'moon', 'cloud',
  'rainbow', 'lightning', 'mountain', 'car', 'sailboat', 'airplane', 'apple', 'cup', 'key',
  'umbrella', 'clock', 'snowman', 'smiley face',
]

document.querySelectorAll('[data-space]').forEach((a) => {
  a.href = SPACE_URL
  a.target = '_blank'
  a.rel = 'noreferrer'
})

// wake up the space early so the chat loads faster
fetch(SPACE_URL + '/healthz', { mode: 'no-cors' }).catch(() => {})

function pad(n) {
  return String(n).padStart(3, '0')
}

function strokeLength(points) {
  let len = 0
  for (let i = 1; i < points.length; i++) {
    len += Math.hypot(points[i][0] - points[i - 1][0], points[i][1] - points[i - 1][1])
  }
  return len
}

function drawInto(svg, strokes, width, height, seconds, pen) {
  const margin = Math.max(width, height) * 0.06
  svg.setAttribute('viewBox', `${-margin} ${-margin} ${width + 2 * margin} ${height + 2 * margin}`)
  svg.style.setProperty('--pen', `${pen}px`)
  const lengths = strokes.map(strokeLength)
  const total = lengths.reduce((a, b) => a + b, 0) || 1
  let t = 0
  strokes.forEach((points, i) => {
    if (!points.length) return
    const path = document.createElementNS(SVG_NS, 'path')
    let d = `M${points[0][0]} ${points[0][1]}`
    for (const [x, y] of points.slice(1)) d += `L${x} ${y}`
    if (points.length === 1) d += 'l0.01 0'
    path.setAttribute('d', d)
    path.setAttribute('pathLength', '1')
    const dur = Math.max((lengths[i] / total) * seconds, 0.05)
    path.style.animationDuration = `${dur}s`
    path.style.animationDelay = `${t}s`
    t += dur + 0.06
    svg.appendChild(path)
  })
  watcher.observe(svg)
}

const watcher = new IntersectionObserver(
  (entries) => {
    entries.forEach((e) => {
      if (e.isIntersecting) {
        e.target.classList.add('is-drawing')
        watcher.unobserve(e.target)
      }
    })
  },
  { threshold: 0.3 },
)

function newSvg(label) {
  const svg = document.createElementNS(SVG_NS, 'svg')
  svg.setAttribute('class', 'drawing')
  svg.setAttribute('role', 'img')
  svg.setAttribute('aria-label', label)
  return svg
}

function showSubjects() {
  const list = document.getElementById('subject-list')
  SUBJECTS.forEach((name, i) => {
    const li = document.createElement('li')
    li.innerHTML = `<span class="mono">${pad(i + 1)}</span><span class="subjects__name">${name}</span>`
    list.appendChild(li)
  })
}

function showExamples(data) {
  const hero = data.hero
  document.getElementById('hero-prompt').textContent = hero.prompt
  drawInto(document.getElementById('hero-drawing'), hero.strokes, hero.width, hero.height, 6, 3)

  const gallery = document.getElementById('gallery')
  data.gallery.forEach((item, i) => {
    const li = document.createElement('li')
    li.className = 'cell'
    const svg = newSvg(`A ${item.label} drawn by PenGPT`)
    li.appendChild(svg)
    li.insertAdjacentHTML('beforeend', `<span class="cell__label"><span class="mono">${pad(i + 1)}</span> ${item.label}</span>`)
    gallery.appendChild(li)
    drawInto(svg, item.strokes, 100, 100, 2, 1.2)
  })
}

showSubjects()
fetch('examples.json')
  .then((r) => r.json())
  .then(showExamples)
  .catch((err) => console.error('could not load examples', err))
