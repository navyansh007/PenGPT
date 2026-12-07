import { useCallback, useEffect, useRef, useState } from 'react'
import { ChatPanel, type Message } from './components/ChatPanel'
import { Sketchpad } from './components/Sketchpad'
import { SubjectIndex } from './components/SubjectIndex'
import { getInfo, sendMessage, type Drawing, type Info } from './lib/api'
import { downloadPng } from './lib/download'

const EMPTY: Drawing = { width: 640, height: 400, items: [] }
const WELCOME: Message = {
  id: 0,
  role: 'bot',
  text: 'Hello. I am a small neural network that draws with a pen. Tell me what to draw, or ask me to write something.',
}

function newSession(): string {
  return typeof crypto !== 'undefined' && 'randomUUID' in crypto
    ? crypto.randomUUID().replace(/-/g, '')
    : Math.random().toString(36).slice(2)
}

function formatParams(n: number): string {
  return n >= 1e6 ? `${(n / 1e6).toFixed(2)}M` : `${Math.round(n / 1e3)}K`
}

function article(word: string): string {
  return /^[aeiou]/i.test(word) ? 'an' : 'a'
}

export default function App() {
  const session = useRef(newSession())
  const nextId = useRef(1)
  const [info, setInfo] = useState<Info | null>(null)
  const [offline, setOffline] = useState(false)
  const [messages, setMessages] = useState<Message[]>([WELCOME])
  const [drawing, setDrawing] = useState<Drawing>(EMPTY)
  const [figure, setFigure] = useState(1)
  const [busy, setBusy] = useState(false)
  const [temperature, setTemperature] = useState(0.25)
  const drawingRef = useRef(drawing)
  const canvasRef = useRef<HTMLElement>(null)

  useEffect(() => {
    drawingRef.current = drawing
  }, [drawing])

  useEffect(() => {
    getInfo()
      .then((i) => {
        setInfo(i)
        setTemperature(i.temperature)
      })
      .catch(() => setOffline(true))
  }, [])

  const push = (role: Message['role'], text: string) =>
    setMessages((m) => [...m, { id: nextId.current++, role, text }])

  const send = useCallback(
    async (text: string) => {
      if (busy) return
      push('user', text)
      setBusy(true)
      try {
        const res = await sendMessage(session.current, text, temperature)
        session.current = res.session
        push('bot', res.reply)
        const prevIds = new Set(drawingRef.current.items.map((it) => it.id))
        if (prevIds.size && res.items.length && !res.items.some((it) => prevIds.has(it.id))) {
          setFigure((f) => f + 1)
        }
        setDrawing(res.items.length ? res : EMPTY)
        setOffline(false)
      } catch {
        push('bot', 'I could not reach the drawing server. Please try again in a moment.')
        setOffline(true)
      } finally {
        setBusy(false)
      }
    },
    [busy, temperature],
  )

  const download = () => {
    if (drawing.items.length) downloadPng(drawing, `pengpt-fig-${String(figure).padStart(2, '0')}.png`)
  }

  const categories = info?.categories ?? []
  const params = info ? formatParams(info.parameters) : '—'
  const hasDrawing = drawing.items.length > 0

  return (
    <div className="page">
      <header className="masthead grid">
        <span className="label col-3">PenGPT / Nº 001</span>
        <span className="label col-3">Generative pen drawing</span>
        <span className="label col-3">{params} parameters · {categories.length || '—'} subjects</span>
        <span className="label col-3 masthead__status">
          <i className={`status-dot${offline ? ' status-dot--off' : busy ? ' status-dot--live' : ''}`} />
          {offline ? 'Server offline' : busy ? 'Drawing' : 'Online'}
        </span>
      </header>

      <section className="hero grid">
        <h1 className="hero__title">
          PenGPT<span className="hero__mark" aria-hidden>.</span>
        </h1>
        <p className="hero__lede">
          A tiny neural network that draws with a pen. Ask it for objects, shapes and words, and it sketches
          them one stroke at a time.
        </p>
        <p className="hero__meta mono">
          LSTM + Mixture density network
          <br />
          Trained from scratch in PyTorch
          <br />
          No external AI services
        </p>
      </section>

      <main className="studio grid">
        <section className="studio__prompt" aria-labelledby="s-prompt">
          <h2 id="s-prompt" className="section-head">
            <span className="section-head__num">01</span> Prompt
          </h2>
          <ChatPanel
            messages={messages}
            busy={busy}
            temperature={temperature}
            onTemperature={setTemperature}
            onSend={send}
          />
        </section>

        <section className="studio__canvas" aria-labelledby="s-canvas" ref={canvasRef}>
          <h2 id="s-canvas" className="section-head">
            <span className="section-head__num">02</span> Canvas
          </h2>
          <Sketchpad drawing={drawing} figure={figure} busy={busy} />
          <div className="toolbar">
            <button className="btn" onClick={() => send('undo')} disabled={busy || !hasDrawing}>
              Undo
            </button>
            <button className="btn" onClick={() => send('clear')} disabled={busy || !hasDrawing}>
              Clear
            </button>
            <button className="btn btn--ink" onClick={download} disabled={!hasDrawing}>
              Download PNG <span aria-hidden>↓</span>
            </button>
          </div>
        </section>
      </main>

      <section className="subjects" aria-labelledby="s-subjects">
        <div className="grid">
          <h2 id="s-subjects" className="section-head col-12">
            <span className="section-head__num">03</span> Index of subjects
          </h2>
        </div>
        <SubjectIndex
          categories={categories}
          busy={busy}
          onPick={(name) => {
            canvasRef.current?.scrollIntoView({ behavior: 'smooth', block: 'start' })
            send(`draw ${article(name)} ${name}`)
          }}
        />
      </section>

      <section className="method" aria-labelledby="s-method">
        <div className="grid">
          <h2 id="s-method" className="section-head col-12">
            <span className="section-head__num">04</span> Method
          </h2>
        </div>
        <div className="method__grid grid">
          <article>
            <p className="stat">100k</p>
            <h3>Drawings</h3>
            <p>Hand-drawn sketches from Google’s Quick, Draw! dataset, 3,000 for each subject, stored as pen strokes.</p>
          </article>
          <article>
            <p className="stat">{params}</p>
            <h3>Parameters</h3>
            <p>A class-conditioned LSTM predicts every pen movement as a mixture of Gaussians, plus when to lift the pen.</p>
          </article>
          <article>
            <p className="stat">6×</p>
            <h3>Attempts</h3>
            <p>Each object is sampled up to six times. The attempt with the least tangled line is kept.</p>
          </article>
          <article>
            <p className="stat">A–Z</p>
            <h3>Lettering</h3>
            <p>Words are written with a single-stroke alphabet built from lines and arcs, with a slight hand wobble.</p>
          </article>
        </div>
      </section>

      <footer className="footer grid">
        <span className="label col-6">PenGPT — built from scratch in PyTorch.</span>
        <span className="label col-6 footer__right">
          Training data:{' '}
          <a href="https://github.com/googlecreativelab/quickdraw-dataset" target="_blank" rel="noreferrer">
            Quick, Draw! dataset
          </a>{' '}
          (CC BY 4.0)
        </span>
      </footer>
    </div>
  )
}
