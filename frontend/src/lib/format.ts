type N = number | null | undefined
const missing = (v: N): v is null | undefined => v === null || v === undefined || Number.isNaN(v)

const tidy = (v: number, digits: number) => (Math.abs(v) < 0.5 * 10 ** -digits ? 0 : v)
export const num = (v: N, digits = 2) => (missing(v) ? 'n/a' : tidy(v, digits).toLocaleString('en-US', { minimumFractionDigits: digits, maximumFractionDigits: digits }))
export const usd = (v: N, digits = 2) => (missing(v) ? 'n/a' : `$${num(v, digits)}`)
export const inr = (v: N, digits = 2) => (missing(v) ? 'n/a' : `₹${v.toLocaleString('en-IN', { minimumFractionDigits: digits, maximumFractionDigits: digits })}`)
export const pct = (v: N, digits = 1) => (missing(v) ? 'n/a' : `${num(v, digits)}%`)
export const signed = (v: N, digits = 1, unit = '%') => (missing(v) ? 'n/a' : `${tidy(v, digits) > 0 ? '+' : tidy(v, digits) < 0 ? '−' : ''}${num(Math.abs(v), digits)}${unit}`)

export const day = (iso?: string | null, withYear = true) =>
  iso ? new Date(iso.length === 7 ? `${iso}-01` : iso).toLocaleDateString('en-GB', { day: 'numeric', month: 'short', ...(withYear && { year: 'numeric' }) }) : 'n/a'
export const month = (iso: string) => new Date(iso.length === 7 ? `${iso}-01` : iso).toLocaleDateString('en-GB', { month: 'short', year: 'numeric' })

export function ago(iso?: string | null) {
  if (!iso) return 'n/a'
  const minutes = Math.max(0, (Date.now() - new Date(iso).getTime()) / 60000)
  if (minutes < 2) return 'just now'
  if (minutes < 60) return `${Math.round(minutes)} min ago`
  if (minutes < 36 * 60) return `${Math.round(minutes / 60)} h ago`
  return `${Math.round(minutes / 1440)} days ago`
}
