// runs the model off the main thread so the page doesn't freeze while drawing
import { Session } from './chat'
import { Model } from './model'

const model = new Model()
let ready: Promise<void> | null = null
let session: Session | null = null

self.onmessage = async (e: MessageEvent) => {
  const { id, message, temperature, base } = e.data
  try {
    ready ??= model.load(base)
    await ready
    session ??= new Session(model)
    if (message === null) {
      self.postMessage({ id, categories: model.meta.categories })
      return
    }
    const reply = await session.handle(message, temperature)
    self.postMessage({ id, reply, ...session.drawing() })
  } catch (err) {
    self.postMessage({ id, error: String(err) })
  }
}
