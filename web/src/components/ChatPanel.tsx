import { useEffect, useRef, useState, type FormEvent } from 'react'

export interface Message {
  id: number
  role: 'user' | 'bot'
  text: string
}

interface Props {
  messages: Message[]
  busy: boolean
  temperature: number
  onTemperature: (value: number) => void
  onSend: (text: string) => void
}

const SUGGESTIONS = [
  'Draw a house, a tree and a sun',
  'Draw a cat, a fish and a butterfly',
  'Draw a sailboat and write "bon voyage"',
  'What can you draw?',
]

export function ChatPanel({ messages, busy, temperature, onTemperature, onSend }: Props) {
  const [text, setText] = useState('')
  const logRef = useRef<HTMLOListElement>(null)
  const inputRef = useRef<HTMLInputElement>(null)
  const typed = useRef(false)
  const started = messages.some((m) => m.role === 'user')

  useEffect(() => {
    if (!busy && typed.current) {
      typed.current = false
      inputRef.current?.focus()
    }
  }, [busy])

  useEffect(() => {
    const log = logRef.current
    if (log) log.scrollTop = log.scrollHeight
  }, [messages])

  const submit = (e: FormEvent) => {
    e.preventDefault()
    const value = text.trim()
    if (!value || busy) return
    typed.current = true
    onSend(value)
    setText('')
  }

  return (
    <div className="chat">
      <ol className="chat__log" ref={logRef} aria-live="polite">
        {messages.map((m, i) => (
          <li key={m.id} className={`chat__msg chat__msg--${m.role}`}>
            <span className="label">
              {String(i + 1).padStart(2, '0')} / {m.role === 'user' ? 'You' : 'PenGPT'}
            </span>
            <p>{m.text}</p>
          </li>
        ))}
        {busy && (
          <li className="chat__msg chat__msg--bot chat__msg--pending">
            <span className="label">PenGPT</span>
            <p>Drawing<span className="ellipsis" /></p>
          </li>
        )}
      </ol>

      <form className="chat__form" onSubmit={submit}>
        <label htmlFor="prompt" className="label">Prompt</label>
        <div className="chat__row">
          <input
            id="prompt"
            ref={inputRef}
            className="chat__input"
            value={text}
            onChange={(e) => setText(e.target.value)}
            placeholder="Draw a house, two trees and a sun"
            maxLength={300}
            autoComplete="off"
            disabled={busy}
          />
          <button className="btn btn--red" type="submit" disabled={busy || !text.trim()}>
            Draw <span aria-hidden>↗</span>
          </button>
        </div>
      </form>

      {!started && (
        <div className="chat__suggest">
          <span className="label">Try</span>
          <ul>
            {SUGGESTIONS.map((s) => (
              <li key={s}>
                <button type="button" className="link" onClick={() => onSend(s)} disabled={busy}>
                  {s}
                </button>
              </li>
            ))}
          </ul>
        </div>
      )}

      <div className="chat__temp">
        <label htmlFor="temp" className="label">Creativity</label>
        <input
          id="temp"
          type="range"
          min={0.05}
          max={0.6}
          step={0.05}
          value={temperature}
          onChange={(e) => onTemperature(Number(e.target.value))}
        />
        <output htmlFor="temp" className="mono">{temperature.toFixed(2)}</output>
        <p className="chat__temp-hint">Low is tidy, high is wild.</p>
      </div>
    </div>
  )
}
