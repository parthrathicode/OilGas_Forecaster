import { Fragment, type ReactNode } from 'react'

/** Small, safe markdown renderer: headings, lists, tables, quotes, bold, italic and code. Output is React nodes, never raw HTML. */
function inline(text: string): ReactNode[] {
  return text.split(/(\*\*[^*]+\*\*|\*[^*\s][^*]*\*|`[^`]+`)/g).map((part, i) => {
    if (part.startsWith('**') && part.length > 4) return <strong key={i}>{inline(part.slice(2, -2))}</strong>
    if (part.startsWith('*') && part.endsWith('*') && part.length > 2) return <em key={i}>{part.slice(1, -1)}</em>
    if (part.startsWith('`') && part.length > 2) return <code key={i} className="rounded bg-raised px-1 font-mono text-[0.92em]">{part.slice(1, -1)}</code>
    return <Fragment key={i}>{part}</Fragment>
  })
}
const cells = (line: string) => line.replace(/^\||\|$/g, '').split('|').map((c) => c.trim())

export function Markdown({ text }: { text: string }) {
  const out: ReactNode[] = []
  const lines = text.split('\n')
  let i = 0
  while (i < lines.length) {
    const line = lines[i]
    const take = (test: (l: string) => boolean) => { const got: string[] = []; while (i < lines.length && test(lines[i])) got.push(lines[i++]); return got }
    if (!line.trim()) { i++; continue }
    if (/^#{1,6} /.test(line)) { out.push(<h4 key={i} className="text-[15.5px]">{inline(line.replace(/^#+ /, ''))}</h4>); i++; continue }
    if (line.startsWith('|')) {
      const key = i
      const rows = take((l) => l.startsWith('|')).filter((l) => !/^\|[\s:|-]+$/.test(l)).map(cells)
      const numeric = (c: number) => rows.slice(1).every((r) => /^\**[−+$₹-]?[\d,.]+/.test(r[c] ?? '') || r[c] === '-')
      out.push(<div key={key} className="overflow-x-auto"><table className="table"><thead><tr>{rows[0].map((c, j) => <th key={j} className={numeric(j) ? 'num' : ''}>{inline(c)}</th>)}</tr></thead>
        <tbody>{rows.slice(1).map((r, k) => <tr key={k}>{r.map((c, j) => <td key={j} className={numeric(j) ? 'num' : ''}>{inline(c)}</td>)}</tr>)}</tbody></table></div>)
      continue
    }
    if (/^[-*] /.test(line)) { const key = i; out.push(<ul key={key}>{take((l) => /^[-*] /.test(l)).map((l, k) => <li key={k}>{inline(l.slice(2))}</li>)}</ul>); continue }
    if (/^\d+\. /.test(line)) { const key = i; out.push(<ol key={key}>{take((l) => /^\d+\. /.test(l)).map((l, k) => <li key={k}>{inline(l.replace(/^\d+\. /, ''))}</li>)}</ol>); continue }
    if (line.startsWith('>')) { const key = i; out.push(<blockquote key={key}>{inline(take((l) => l.startsWith('>')).map((l) => l.replace(/^> ?/, '')).join(' '))}</blockquote>); continue }
    const key = i
    out.push(<p key={key}>{inline(take((l) => Boolean(l.trim()) && !/^(#{1,6} |\||[-*] |\d+\. |>)/.test(l)).join(' '))}</p>)
    if (i === key) i++
  }
  return <div className="prose text-[14.5px]">{out}</div>
}
