export type Point = [number, number]

export interface DrawItem {
  id: number
  kind: 'sketch' | 'text'
  label: string
  strokes: Point[][]
}

export interface Drawing {
  width: number
  height: number
  items: DrawItem[]
}

export interface ChatResponse extends Drawing {
  reply: string
}

const worker = new Worker(new URL('./worker.ts', import.meta.url), { type: 'module' })
const pending = new Map<number, { resolve: (v: any) => void; reject: (e: Error) => void }>()
let nextId = 1

worker.onmessage = (e) => {
  const job = pending.get(e.data.id)
  if (!job) return
  pending.delete(e.data.id)
  if (e.data.error) job.reject(new Error(e.data.error))
  else job.resolve(e.data)
}

function ask<T>(message: string | null, temperature = 0.25): Promise<T> {
  const id = nextId++
  return new Promise((resolve, reject) => {
    pending.set(id, { resolve, reject })
    worker.postMessage({ id, message, temperature, base: new URL('.', location.href).href })
  })
}

// resolves once the model files are downloaded and loaded
export function loadModel(): Promise<{ categories: string[] }> {
  return ask(null)
}

export function sendMessage(message: string, temperature: number): Promise<ChatResponse> {
  return ask(message, temperature)
}
