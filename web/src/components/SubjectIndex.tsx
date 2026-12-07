interface Props {
  categories: string[]
  busy: boolean
  onPick: (subject: string) => void
}

/** Numbered index of every subject the model can draw. */
export function SubjectIndex({ categories, busy, onPick }: Props) {
  return (
    <ol className="index">
      {categories.map((name, i) => (
        <li key={name}>
          <button type="button" className="index__cell" onClick={() => onPick(name)} disabled={busy}>
            <span className="mono">{String(i + 1).padStart(3, '0')}</span>
            <span className="index__name">{name}</span>
            <span className="index__arrow" aria-hidden>↗</span>
          </button>
        </li>
      ))}
    </ol>
  )
}
