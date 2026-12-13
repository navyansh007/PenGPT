// the chat logic, same replies as pengpt/chat.py
import type { Drawing } from './api'
import { layout, type Item } from './canvas'
import { supported, textStrokes } from './font'
import type { Model } from './model'
import { parse, type Request } from './parser'
import { Rng } from './rng'

const MAX_ITEMS = 40
const MAX_MESSAGE = 300

const HELP = `Ask in plain English, for example:
  draw a cat and a house
  draw three small stars and a big sun
  write "hello world"
  add a tree                (keeps the current drawing)
Commands:
  /list           things I can draw
  /undo           remove the last thing added
  /clear          start a new drawing
  /seed N         make results repeatable`

function describe(requests: Request[]): string {
  const parts = requests.map((r) => {
    if (r.kind === 'text') return `the words "${r.value}"`
    if (r.count === 1) return ('aeiou'.includes(r.value[0].toLowerCase()) ? 'an ' : 'a ') + r.value
    return `${r.count} ${r.value}${/(sh|ch|x|s)$/.test(r.value) ? 'es' : 's'}`
  })
  const text = parts.length > 1 ? parts.slice(0, -1).join(', ') + ' and ' + parts[parts.length - 1] : parts[0]
  return `Here you go: ${text}.`
}

export class Session {
  private items: Item[] = []
  private history: number[] = []
  private nextId = 1
  private rng = new Rng()
  private model: Model

  constructor(model: Model) {
    this.model = model
  }

  drawing(): Drawing {
    return layout(this.items)
  }

  async handle(message: string, temperature: number): Promise<string> {
    this.model.temperature = Math.min(Math.max(temperature, 0.05), 1)
    const msg = message.trim().slice(0, MAX_MESSAGE)
    if (!msg) return ''
    if (msg.startsWith('/')) return this.command(msg)
    const low = msg.toLowerCase().replace(/^[ .!?]+|[ .!?]+$/g, '')
    if (['hi', 'hello', 'hey', 'hii', 'yo', 'good morning', 'good evening'].includes(low))
      return 'Hello! What should I draw? For example: draw a cat under the sun.'
    if (['thanks', 'thank you', 'thx', 'nice', 'cool', 'great'].includes(low))
      return 'Glad you like it! Want me to draw something else?'
    if (['help', 'what can you do'].includes(low)) return HELP
    if (['what can you draw', 'list'].includes(low)) return this.command('/list')
    if (['clear', 'start over', 'reset', 'new'].includes(low)) return this.command('/clear')
    if (['undo', 'remove that', 'remove last'].includes(low)) return this.command('/undo')

    const parsed = parse(msg, this.model.meta.categories)
    parsed.items = parsed.items.filter((r) => r.kind !== 'text' || [...r.value].some(supported))
    if (!parsed.items.length) {
      if (parsed.unknown.length)
        return `Sorry, I can't draw ${parsed.unknown.join(', ')} yet. Type /list to see what I can draw.`
      return "I didn't catch what to draw. Try: draw a cat and a tree. Type /help for more."
    }
    const onlyText = parsed.items.every((r) => r.kind === 'text')
    const keep = parsed.append || (onlyText && this.items.length > 0)
    const adding = parsed.items.reduce((a, r) => a + r.count, 0)
    if ((keep ? this.items.length : 0) + adding > MAX_ITEMS)
      return `That's a lot of drawing! The canvas holds up to ${MAX_ITEMS} things.`
    if (!keep) {
      this.items = []
      this.history = []
    }

    const sketches = parsed.items.flatMap((r) => (r.kind === 'sketch' ? Array(r.count).fill(r.value) : []))
    const drawn = await this.model.draw(sketches, this.rng)
    const added: Item[] = []
    for (const r of parsed.items) {
      for (let i = 0; i < r.count; i++) {
        const strokes = r.kind === 'text' ? textStrokes(r.value, this.rng) : drawn.shift()!
        added.push({ id: this.nextId++, kind: r.kind, label: r.value, strokes, size: r.size })
      }
    }
    this.items.push(...added)
    this.history.push(added.length)
    return describe(parsed.items)
  }

  private command(msg: string): string {
    const [name, ...rest] = msg.slice(1).split(' ')
    const arg = rest.join(' ').trim()
    if (name === 'help') return HELP
    if (name === 'list') return `I can draw: ${this.model.meta.categories.join(', ')}.\nI can also write text.`
    if (name === 'clear') {
      this.items = []
      this.history = []
      return 'Canvas cleared.'
    }
    if (name === 'undo') {
      const n = this.history.pop()
      if (n === undefined) return 'Nothing to undo.'
      this.items = this.items.slice(0, -n)
      return this.items.length ? 'Removed the last addition.' : 'Removed it. The canvas is empty now.'
    }
    if (name === 'save') return 'Use the Download button to save the drawing.'
    if (name === 'seed') {
      const s = parseInt(arg, 10)
      if (Number.isNaN(s)) return 'Usage: /seed 42'
      this.rng = new Rng(s)
      return `Seed set to ${s}.`
    }
    return `Unknown command /${name}. Type /help.`
  }
}
