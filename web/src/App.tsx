import { useCallback, useEffect, useRef, useState } from 'react'
import { ChatPanel, type Message } from './components/ChatPanel'
import { Sketchpad } from './components/Sketchpad'
import { loadModel, sendMessage, type Drawing } from './lib/api'
import { downloadPng } from './lib/download'

const EMPTY: Drawing = { width: 640, height: 400, items: [] }
const WELCOME: Message = {
  id: 0,
  role: 'bot',
  text: 'Hi! I draw things with a pen. Tell me what to draw, or ask me to write something.',
}

export default function App() {
  const nextId = useRef(1)
  const [loading, setLoading] = useState(true)
  const [failed, setFailed] = useState(false)
  const [messages, setMessages] = useState<Message[]>([WELCOME])
  const [drawing, setDrawing] = useState<Drawing>(EMPTY)
  const [figure, setFigure] = useState(1)
  const [busy, setBusy] = useState(false)
  const [temperature, setTemperature] = useState(0.25)
  const drawingRef = useRef(drawing)

  useEffect(() => {
    drawingRef.current = drawing
  }, [drawing])

  useEffect(() => {
    loadModel()
      .then(() => setLoading(false))
      .catch(() => setFailed(true))
  }, [])

  const push = (role: Message['role'], text: string) =>
    setMessages((m) => [...m, { id: nextId.current++, role, text }])

  const send = useCallback(
    async (text: string) => {
      if (busy) return
      push('user', text)
      setBusy(true)
      try {
        const res = await sendMessage(text, temperature)
        push('bot', res.reply)
        const prevIds = new Set(drawingRef.current.items.map((it) => it.id))
        if (prevIds.size && res.items.length && !res.items.some((it) => prevIds.has(it.id))) {
          setFigure((f) => f + 1)
        }
        setDrawing(res.items.length ? res : EMPTY)
      } catch {
        push('bot', 'Something went wrong while drawing. Try reloading the page.')
      } finally {
        setBusy(false)
      }
    },
    [busy, temperature],
  )

  const download = () => {
    if (drawing.items.length) downloadPng(drawing, `pengpt-fig-${String(figure).padStart(2, '0')}.png`)
  }

  const hasDrawing = drawing.items.length > 0

  return (
    <div className="page">
      <header className="topbar">
        <h1 className="brand">
          PenGPT<span className="brand__dot">.</span>
        </h1>
        <span className="label topbar__status">
          <i className={`status-dot${failed ? ' status-dot--off' : busy || loading ? ' status-dot--live' : ''}`} />
          {failed ? 'Model failed to load' : loading ? 'Loading model' : busy ? 'Drawing' : 'Ready'}
        </span>
      </header>

      <main className="studio grid">
        <section className="studio__prompt">
          <ChatPanel
            messages={messages}
            busy={busy}
            temperature={temperature}
            onTemperature={setTemperature}
            onSend={send}
          />
        </section>

        <section className="studio__canvas">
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
    </div>
  )
}
