import { AnimatePresence, motion } from 'motion/react'
import { useEffect, useRef, useState, type FormEvent } from 'react'
import { Figure } from '../charts/Figure'
import { bars, fan, lines, role, type Option } from '../charts/options'
import { post } from '../lib/api'
import type { ChatChart, ChatReply } from '../lib/types'
import { Icon } from './Icons'
import { Mark } from './Logo'
import { Markdown } from './Markdown'
import { cx, Go } from './ui'

interface Message { id: number; role: 'user' | 'assistant'; text: string; reply?: ChatReply; failed?: boolean }
const STARTERS = ['Where will crude be in 30 days?', 'What if Hormuz closes?', 'Why does petrol cost so much?', 'How accurate are the forecasts?', 'Summarise the latest news', 'Tanker attacked near the Strait of Hormuz, crew evacuated']
const PAGE: Record<string, string> = { '/dashboard': 'Open the dashboard', '/forecast': 'Open the 30-day forecast', '/outlook': 'Open the 3-year outlook', '/news': 'Open news risk', '/map': 'Open the map', '/scenarios': 'Open scenarios', '/india': 'Open India impact', '/lab': 'Open the Model Lab', '/accuracy': 'See the accuracy of every model' }
let saved: Message[] = []

function chatOption(c: ChatChart): Option {
  const x = c.x.map(String)
  if (c.type === 'fan') return fan({ history: c.history!, dates: x, path: c.projected, predictedName: c.title.includes('months') ? 'Predicted 3 months earlier' : undefined, median: c.median!, lo80: c.lo80!, hi80: c.hi80!, lo95: c.lo95, hi95: c.hi95 })
  if (c.type === 'compare') return { ...lines({ x, unit: '$', series: [{ name: 'Scenario path (simulated)', values: c.scenario!, colour: role('scenario') }, { name: 'Baseline path (simulated)', values: c.baseline!, colour: role('forecast') }, { name: '80% low', values: c.lo!, colour: role('scenario'), dash: true, width: 1 }, { name: '80% high', values: c.hi!, colour: role('scenario'), dash: true, width: 1 }] }) }
  if (c.type === 'line') return lines({ x, unit: '$', hideLegend: true, series: c.series!.map((s) => ({ name: s.name, values: s.values, colour: role(s.role) })) })
  if (c.type === 'bars') return bars({ x, unit: c.unit, digits: 2, series: c.series!.map((s) => ({ name: s.name, values: s.values, colour: role(s.role) })) })
  return bars({ x, unit: c.unit, digits: c.unit ? 1 : 0, horizontal: true, labels: true, diverging: c.diverging, series: [{ name: c.title, values: c.values! }] })
}
function chatTable(c: ChatChart) {
  const columns = c.series ? c.series.map((s) => [s.name, s.values] as const) : ([['Value', c.values], ['Simulated path', c.projected], ['Median', c.median], ['80% low', c.lo80 ?? c.lo], ['80% high', c.hi80 ?? c.hi], ['Baseline', c.baseline], ['Scenario', c.scenario]] as const).filter((v) => v[1])
  return { columns: ['', ...columns.map((v) => v[0])], rows: c.x.map((x, i) => [x, ...columns.map((v) => v[1]![i])]) }
}

export function Chat({ height = 'calc(100dvh - 60px)' }: { height?: string }) {
  const [messages, setMessages] = useState<Message[]>(saved)
  const [text, setText] = useState('')
  const [busy, setBusy] = useState(false)
  const end = useRef<HTMLDivElement>(null)
  const box = useRef<HTMLDivElement>(null)
  const next = useRef(saved.length)
  useEffect(() => { saved = messages; const b = box.current; if (b && messages.length) b.scrollTo({ top: b.scrollHeight, behavior: 'smooth' }) }, [messages, busy])
  const ask = async (question: string) => {
    const message = question.trim()
    if (!message || busy) return
    const history = messages.filter((m) => !m.failed).slice(-6).map((m) => ({ role: m.role, message: m.text.slice(0, 5900), topic: m.reply?.topic }))
    setMessages((m) => [...m, { id: next.current++, role: 'user', text: message }]); setText(''); setBusy(true)
    try {
      const [reply] = await Promise.all([post<ChatReply>('chat', { message, history }), new Promise((r) => setTimeout(r, 420))])
      setMessages((m) => [...m, { id: next.current++, role: 'assistant', text: reply.markdown, reply }])
    } catch (e) { setMessages((m) => [...m, { id: next.current++, role: 'assistant', text: (e as Error).message, failed: true }]) } finally { setBusy(false) }
  }
  const submit = (e: FormEvent) => { e.preventDefault(); void ask(text) }
  const last = messages.at(-1), engine = [...messages].reverse().find((m) => m.reply)?.reply?.engine
  return (
    <div className="mx-auto flex w-full max-w-[860px] flex-col px-4 sm:px-6" style={{ height }}>
      <div ref={box} className="no-scrollbar min-h-0 flex-1 overflow-y-auto py-6" role="log" aria-label="Conversation" aria-live="polite">
        {!messages.length && <div className="grid min-h-full content-center py-6"><Mark size={52} animate /><h1 className="mt-5 text-[30px] tracking-[-0.03em]">Ask about oil</h1><p className="mt-1.5 max-w-[56ch]">Answers use the prices, forecasts, news and test results on the other pages. You can also paste a headline and have it scored.</p>
          <div className="mt-6 grid gap-2 sm:grid-cols-2">{STARTERS.map((s) => <button key={s} onClick={() => void ask(s)} className="rounded-lg border border-line bg-panel px-4 py-3 text-left text-[14.5px] text-ink transition-colors hover:border-line-strong hover:bg-raised">{s}</button>)}</div></div>}
        <div className="grid gap-6">
          {messages.map((m) => m.role === 'user' ? (
            <motion.p key={m.id} initial={{ opacity: 0, y: 8 }} animate={{ opacity: 1, y: 0 }} className="ml-auto max-w-[80%] rounded-xl rounded-br-[4px] bg-blue-soft px-4 py-2.5 text-[15px] text-ink">{m.text}</motion.p>
          ) : (
            <motion.article key={m.id} initial={{ opacity: 0, y: 8 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.35 }} className="flex min-w-0 gap-3"><Mark size={26} /><div className="min-w-0 flex-1">
              {m.failed ? <p role="alert" className="text-down">{m.text}</p> : <Markdown text={m.text} />}
              {m.reply?.chart && <Figure className="mt-4" title={m.reply.chart.title} height={m.reply.chart.type === 'bar' ? 60 + m.reply.chart.x.length * 30 : 250} deps={[m.reply]} build={() => chatOption(m.reply!.chart!)} table={() => chatTable(m.reply!.chart!)} />}
              {m.reply?.link && <Go to={m.reply.link} className="mt-3">{PAGE[m.reply.link] ?? 'Open the page'}</Go>}
            </div></motion.article>
          ))}
          <AnimatePresence>{busy && <motion.div key="typing" initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0, transition: { duration: 0 } }} className="flex items-center gap-3" role="status" aria-label="Writing an answer"><Mark size={26} /><span className="flex gap-1.5">{[0, 1, 2].map((i) => <motion.span key={i} className="h-1.5 w-1.5 rounded-full bg-ink-3" animate={{ opacity: [0.25, 1, 0.25] }} transition={{ duration: 1.1, repeat: Infinity, delay: i * 0.18 }} />)}</span></motion.div>}</AnimatePresence>
        </div>
        <div ref={end} />
      </div>
      <div className="border-t border-line pb-4 pt-3">
        {!busy && last?.reply && last.reply.suggestions.length > 0 && <div className="no-scrollbar mb-3 flex gap-2 overflow-x-auto">{last.reply.suggestions.map((s) => <button key={s} onClick={() => void ask(s)} className="shrink-0 rounded-md border border-line-strong px-3 py-1.5 text-[13.5px] text-ink-2 transition-colors hover:bg-raised hover:text-ink">{s}</button>)}</div>}
        <form onSubmit={submit} className="flex gap-2"><label htmlFor="ask" className="sr-only">Your question</label><input id="ask" className="field flex-1" autoComplete="off" maxLength={500} value={text} onChange={(e) => setText(e.target.value)} placeholder="Ask a question or paste a headline" /><button className="btn btn-primary !px-3.5" aria-label="Send" disabled={busy || !text.trim()}><Icon name="send" /></button></form>
        <div className="mt-2 flex flex-wrap justify-between gap-x-4 text-[13px] text-ink-3"><span>{engine === 'Gemini' ? 'Answers by Gemini, using this platform\u2019s data. Your questions are sent to Google.' : 'Built-in analyst. Runs on this computer and needs no internet.'}</span>{messages.length > 0 && <button className={cx('hover:text-ink')} onClick={() => setMessages([])}>Clear conversation</button>}</div>
      </div>
    </div>
  )
}
