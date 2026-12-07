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
  session: string
  reply: string
}

export interface Info {
  categories: string[]
  parameters: number
  temperature: number
}

/** Fetches the list of drawable subjects and model facts. */
export async function getInfo(): Promise<Info> {
  const res = await fetch('/api/info')
  if (!res.ok) throw new Error(`Server returned ${res.status}`)
  return res.json()
}

/** Sends one chat message and returns the reply with the updated drawing. */
export async function sendMessage(
  session: string,
  message: string,
  temperature: number,
): Promise<ChatResponse> {
  const res = await fetch('/api/chat', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ session, message, temperature }),
  })
  if (!res.ok) throw new Error(`Server returned ${res.status}`)
  return res.json()
}
