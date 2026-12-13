// pings the space every 12 hours so it doesn't go to sleep
export default async () => {
  const url = process.env.SPACE_URL
  if (!url) {
    return new Response('SPACE_URL is not set', { status: 500 })
  }
  try {
    const res = await fetch(`${url}/healthz`)
    console.log(`pinged ${url}/healthz -> ${res.status}`)
    return new Response(`ok ${res.status}`)
  } catch (err) {
    console.log(`ping failed: ${err}`)
    return new Response('ping failed', { status: 502 })
  }
}

export const config = {
  schedule: '0 */12 * * *',
}
