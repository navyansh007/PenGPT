// turns a chat message into things to draw, same rules as pengpt/parser.py

const NUMBERS: Record<string, number> = {
  a: 1, an: 1, one: 1, two: 2, three: 3, four: 4, five: 5, six: 6, seven: 7, eight: 8, nine: 9,
  ten: 10, couple: 2, few: 3, some: 3, several: 4, many: 6, lots: 6,
}
const SIZES: Record<string, number> = {
  tiny: 0.6, small: 0.75, little: 0.75, big: 1.35, large: 1.35, huge: 1.6, giant: 1.6,
}
const ALIASES: Record<string, string> = {
  kitty: 'cat', kitten: 'cat', puppy: 'dog', doggy: 'dog', plane: 'airplane', aeroplane: 'airplane',
  jet: 'airplane', boat: 'sailboat', ship: 'sailboat', smiley: 'smiley face', smile: 'smiley face',
  face: 'smiley face', emoji: 'smiley face', mug: 'cup', flowers: 'flower', rose: 'flower',
  sunshine: 'sun', bolt: 'lightning', thunder: 'lightning', hill: 'mountain', peak: 'mountain',
  home: 'house', automobile: 'car', rhombus: 'diamond', box: 'square', rectangle: 'square',
  ring: 'circle', ellipse: 'circle', oval: 'circle', wave: 'squiggle', curve: 'squiggle',
  wiggle: 'squiggle', squiggly: 'squiggle', zig: 'zigzag', stroke: 'line', straight: 'line',
  crescent: 'moon', watch: 'clock', brolly: 'umbrella', fishes: 'fish',
}
const STOPWORDS = new Set(
  `draw sketch make create show give paint doodle me please can you could would i want like
  and with the of on in at to for some also add plus next beside then it its them that this
  picture image drawing one more another again please thanks thank hi hello hey
  under over above below near behind front top bottom between inside around left right side`.split(/\s+/),
)
const SUFFIX_WORDS = ['line', 'lines', 'shape', 'shapes']
const ADD_WORDS = ['add', 'also', 'and', 'plus', 'another', 'more']
const TEXT_VERBS = '(?:write|text|say|spell|label|caption|sign)'
const MAX_COUNT = 12

export interface Request {
  kind: 'sketch' | 'text'
  value: string
  count: number
  size: number
}

export interface Parsed {
  items: Request[]
  append: boolean
  unknown: string[]
}

function singular(word: string): string[] {
  const out = [word]
  if (word.endsWith('ies')) out.push(word.slice(0, -3) + 'y')
  if (word.endsWith('es')) out.push(word.slice(0, -2))
  if (word.endsWith('s')) out.push(word.slice(0, -1))
  return out
}

function normalize(name: string): string {
  let words: string[] = name.toLowerCase().match(/[a-z0-9]+/g) ?? []
  if (words.length > 1 && words[0] === 'the') words = words.slice(1)
  return words.join(' ')
}

function lookup(phrase: string, index: Map<string, string>): string | null {
  for (const cand of singular(phrase)) {
    if (index.has(cand)) return index.get(cand)!
    const alias = ALIASES[cand]
    if (alias && index.has(normalize(alias))) return index.get(normalize(alias))!
  }
  return null
}

// similarity like python's difflib ratio
function longestMatch(a: string, b: string): number {
  if (!a || !b) return 0
  let best = 0
  let bi = 0
  let bj = 0
  for (let i = 0; i < a.length; i++)
    for (let j = 0; j < b.length; j++) {
      let k = 0
      while (i + k < a.length && j + k < b.length && a[i + k] === b[j + k]) k++
      if (k > best) {
        best = k
        bi = i
        bj = j
      }
    }
  if (!best) return 0
  return best + longestMatch(a.slice(0, bi), b.slice(0, bj)) + longestMatch(a.slice(bi + best), b.slice(bj + best))
}

function closeMatch(word: string, options: string[], cutoff = 0.8): string | null {
  let best: string | null = null
  let score = cutoff
  for (const o of options) {
    const r = (2 * longestMatch(word, o)) / (word.length + o.length)
    if (r >= score) {
      score = r
      best = o
    }
  }
  return best
}

export function parse(message: string, categories: string[]): Parsed {
  const index = new Map(categories.map((c) => [normalize(c), c]))
  const msg = message.trim()
  const low = msg.toLowerCase()
  const result: Parsed = { items: [], append: !!low && ADD_WORDS.includes(low.split(' ')[0]), unknown: [] }

  const texts: [number, string][] = []
  const pattern = /"([^"]+)"|“([^”]+)”|(?<![a-z])'([^']+)'/gi
  for (const m of msg.matchAll(pattern)) texts.push([m.index ?? 0, (m[1] ?? m[2] ?? m[3])!])
  let rest = msg.replace(pattern, ' ')
  if (!texts.length) {
    const re = new RegExp(`\\b${TEXT_VERBS}\\b\\s+(?:the\\s+)?(?:words?\\s+|text\\s+)?(.+)$`, 'i')
    const m = rest.match(re)
    if (m && m.index !== undefined) {
      texts.push([m.index, m[1].trim().replace(/^[ .!?]+|[ .!?]+$/g, '')])
      rest = rest.slice(0, m.index)
    }
  }
  rest = rest.replace(new RegExp(`\\b${TEXT_VERBS}\\b`, 'gi'), ' ')

  const sketches: Request[] = []
  const words = rest.toLowerCase().match(/[a-z0-9]+/g) ?? []
  let i = 0
  let count: number | null = null
  let size = 1
  while (i < words.length) {
    const w = words[i]
    if (/^\d+$/.test(w)) {
      count = parseInt(w, 10)
      i++
      continue
    }
    if (w in NUMBERS && !((w === 'a' || w === 'an') && count)) {
      count = NUMBERS[w]
      i++
      continue
    }
    if (w in SIZES) {
      size = SIZES[w]
      i++
      continue
    }
    let match: string | null = null
    let used = 1
    for (const n of [5, 4, 3, 2, 1]) {
      if (i + n <= words.length) {
        match = lookup(words.slice(i, i + n).join(' '), index)
        if (match) {
          used = n
          break
        }
      }
    }
    if (!match && !STOPWORDS.has(w) && w.length > 2) {
      const close = closeMatch(w, [...index.keys()])
      if (close) match = index.get(close)!
      else result.unknown.push(w)
    }
    if (match && match !== 'line' && i + used < words.length && SUFFIX_WORDS.includes(words[i + used])) used++
    if (match) {
      sketches.push({ kind: 'sketch', value: match, count: Math.min(count || 1, MAX_COUNT), size })
      count = null
      size = 1
    }
    i += used
  }

  texts.sort((a, b) => a[0] - b[0])
  result.items = [...sketches, ...texts.map(([, t]): Request => ({ kind: 'text', value: t, count: 1, size: 1 }))]
  return result
}
