import { AnimatePresence, motion } from 'motion/react'
import { useMemo, useState, type FormEvent, useEffect } from 'react'
import { Figure } from '../charts/Figure'
import { bars, scatter } from '../charts/options'
import { Icon } from '../components/Icons'
import { cx, DirectionTag, Gauge, Go, Load, Page, Panel, RiskTag, Section, Segmented } from '../components/ui'
import { post, useApi, usePlatform } from '../lib/api'
import { ago, num, pct } from '../lib/format'
import { C } from '../lib/palette'
import type { Analysis, Direction, Headline, News as Feed } from '../lib/types'

const COLOUR: Record<Direction, string> = { Bullish: C.up, Neutral: C.neutral, Bearish: C.down }
const EXAMPLES = ['Iran closes the Strait of Hormuz after new strikes', 'OPEC+ agrees to raise output by 500,000 barrels a day', 'Ceasefire talks ease fears of supply disruption in the Gulf', 'US crude stockpiles fall more than expected as refinery runs climb', 'China manufacturing slump deepens worries over fuel demand']

export function Analyser({ large = false, auto = false }: { large?: boolean; auto?: boolean }) {
  const { status } = usePlatform()
  const [text, setText] = useState(EXAMPLES[0])
  const [result, setResult] = useState<Analysis | null>(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const run = async (value: string) => {
    if (value.trim().length < 8) { setError('Enter a headline of at least a few words.'); return }
    setBusy(true); setError('')
    try { setResult(await post<Analysis>('news/analyze', { text: value.trim() })) } catch (e) { setError((e as Error).message) } finally { setBusy(false) }
  }
  // On a slide the first example is scored at once, so the audience sees a result straight away.
  useEffect(() => { if (auto && status?.news_ready) void run(EXAMPLES[0]) }, [auto, status?.news_ready])
  const submit = (e: FormEvent) => { e.preventDefault(); void run(text) }
  const peak = result ? Math.max(0.02, ...result.words.map((w) => Math.abs(w.effect))) : 1
  return (
    <Panel title="Try a headline" note="Scored by the same models as the live feed" className={large ? '!p-7' : ''}>
      <form onSubmit={submit} className="flex flex-col gap-3 sm:flex-row"><label className="sr-only" htmlFor="headline">Headline</label><input id="headline" className="field flex-1" maxLength={300} value={text} onChange={(e) => setText(e.target.value)} placeholder="Paste a news headline" /><button className="btn btn-primary" disabled={busy || !status?.news_ready}>{busy ? 'Reading' : 'Analyse'}</button></form>
      <div className="mt-3 flex flex-wrap gap-2">{EXAMPLES.map((e) => <button key={e} type="button" disabled={busy} onClick={() => { setText(e); void run(e) }} className="rounded-md border border-line px-2.5 py-1 text-left text-[13px] text-ink-3 transition-colors hover:border-line-strong hover:text-ink-2">{e}</button>)}</div>
      {error && <p role="alert" className="mt-3 text-[14px] text-down">{error}</p>}
      <AnimatePresence mode="wait">
        {result && <motion.div key={result.headline} initial={{ opacity: 0, y: 8 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0 }} transition={{ duration: 0.3 }} className="mt-5 grid gap-x-10 gap-y-6 border-t border-line pt-5 lg:grid-cols-2" aria-live="polite">
          <div>
            <h4 className="text-[14px]">Effect on crude</h4>
            <div className="mt-2 grid gap-2">{(['Bullish', 'Neutral', 'Bearish'] as Direction[]).map((k) => { const p = (result.direction_probabilities?.[k] ?? 0) * 100; return (
              <div key={k} className="grid grid-cols-[72px_1fr_44px] items-center gap-3 text-[13.5px]"><span className={cx(k === result.direction && 'font-medium text-ink')}>{k}</span><span className="h-2.5 overflow-hidden rounded-[3px] bg-line"><motion.span className="block h-full rounded-[3px]" style={{ background: COLOUR[k] }} initial={{ width: 0 }} animate={{ width: `${p}%` }} transition={{ duration: 0.6, ease: 'easeOut' }} /></span><span className="tnum text-right text-ink">{pct(p, 0)}</span></div>) })}</div>
            <h4 className="mt-5 text-[14px]">Tone of the words</h4>
            <p className="mt-1 text-[13.5px]">{result.sentiment}, {pct(result.confidence, 0)} (FinBERT). Tone and price effect are separate: bad news for the world is often good for the oil price.</p>
          </div>
          <div>
            <h4 className="text-[14px]">Which words mattered</h4>
            <p className="mt-2 leading-[2.1]">{result.words.map((w, i) => <span key={i} title={`${w.effect >= 0 ? 'Supports' : 'Opposes'} the reading by ${Math.abs(w.effect * 100).toFixed(1)} points`} className="mr-1 rounded px-1 py-0.5 text-ink" style={{ background: `color-mix(in srgb, ${w.effect >= 0 ? C.forecast : C.scenario} ${Math.round((Math.abs(w.effect) / peak) * 70)}%, transparent)` }}>{w.word}</span>)}</p>
            <p className="mt-1 text-[13px] text-ink-3">Each word was removed in turn. Blue words support the {result.direction.toLowerCase()} reading, amber words argue against it.</p>
            <dl className="mt-4 grid grid-cols-2 gap-x-6 gap-y-3 text-[13.5px]"><div><dt className="text-ink-3">Event</dt><dd className="text-ink">{result.event}</dd></div><div><dt className="text-ink-3">Risk score</dt><dd className="text-ink">{num(result.risk_score)} <span className="ml-1"><RiskTag level={result.risk_level} /></span></dd></div><div className="col-span-2"><dt className="text-ink-3">Places and organisations</dt><dd className="text-ink">{result.entities.map((e) => e.name).join(', ') || 'None recognised'}</dd></div></dl>
          </div>
          <p className="lg:col-span-2">{result.reasoning}</p>
        </motion.div>}
      </AnimatePresence>
    </Panel>
  )
}

function Row({ h }: { h: Headline }) {
  const [open, setOpen] = useState(false)
  return (
    <li className="border-t border-line first:border-0">
      <div className="grid grid-cols-[1fr_auto] items-start gap-x-4 gap-y-1 py-3 sm:grid-cols-[1fr_84px_96px_32px]">
        <div className="min-w-0">{h.link ? <a href={h.link} target="_blank" rel="noreferrer noopener" className="text-[14.5px] leading-snug text-ink hover:underline">{h.title}</a> : <span className="text-[14.5px] text-ink">{h.title}</span>}
          <p className="mt-0.5 text-[13px] text-ink-3">{h.source}, {ago(h.published)}{h.coverage > 1 && `, ${h.coverage} similar reports`}. {h.event}</p></div>
        <DirectionTag value={h.direction} />
        <div className="hidden items-center gap-2 sm:flex"><span className="h-1.5 w-12 overflow-hidden rounded-full bg-line"><span className="block h-full bg-amber" style={{ width: `${h.risk_score * 100}%` }} /></span><span className="tnum text-[13px] text-ink">{num(h.risk_score)}</span></div>
        <button className="icon-btn -my-1 hidden sm:inline-grid" aria-expanded={open} aria-label={`Explain: ${h.title}`} onClick={() => setOpen(!open)}><Icon name="down" size={16} style={{ transform: open ? 'rotate(180deg)' : undefined, transition: 'transform .2s' }} /></button>
      </div>
      <AnimatePresence initial={false}>{open && <motion.p initial={{ height: 0, opacity: 0 }} animate={{ height: 'auto', opacity: 1 }} exit={{ height: 0, opacity: 0 }} transition={{ duration: 0.22 }} className="overflow-hidden text-[13.5px]"><span className="block pb-4">{h.reasoning}</span></motion.p>}</AnimatePresence>
    </li>
  )
}

const count = (o: Record<string, number>, n = 9) => Object.entries(o).slice(0, n)

function Body({ n }: { n: Feed }) {
  const [filter, setFilter] = useState<'All' | Direction>('All')
  const [event, setEvent] = useState('')
  const [query, setQuery] = useState('')
  const [order, setOrder] = useState<'newest' | 'risk'>('newest')
  const [all, setAll] = useState(false)
  const list = useMemo(() => n.headlines.filter((h) => (filter === 'All' || h.direction === filter) && (!event || h.event === event) && `${h.title} ${h.source}`.toLowerCase().includes(query.toLowerCase())).sort((a, b) => (order === 'risk' ? b.risk_score - a.risk_score : 0)), [n, filter, event, query, order])
  const shown = all ? list : list.slice(0, 12)
  return (<>
    <div className="grid items-start gap-4 lg:grid-cols-[320px_minmax(0,1fr)]">
      <Panel title="News risk index" note={n.live ? 'From the live feed' : 'From stored headlines, not live'}>
        <Gauge value={n.aggregate_risk} level={n.risk_level} label="News risk index" size={230} />
        <p className="mt-2 text-center"><b className="font-medium text-ink">{n.risk_level}.</b> {n.gauge.description}</p>
        <dl className="mt-4 grid grid-cols-3 border-t border-line pt-3 text-center">{([['Bullish', n.bullish], ['Neutral', n.neutral], ['Bearish', n.bearish]] as const).map(([k, v]) => <div key={k}><dd className="tnum text-[21px] font-semibold text-ink">{v}</dd><dt className="text-[13px]" style={{ color: k === 'Neutral' ? C.ink2 : COLOUR[k] }}>{k}</dt></div>)}</dl>
        <p className="mt-3 text-[13px] text-ink-3">Average of {n.total_analyzed} headline scores. A headline loses half its weight every {n.half_life_hours} hours. Without that weighting the index would read {num(n.unweighted_risk)}.</p>
      </Panel>
      <Panel title="Main stories" note="Headlines about the same story, grouped by meaning" actions={<Go to="/map">On the map</Go>}>
        <ol className="grid gap-x-10 md:grid-cols-2">{n.stories.slice(0, 8).map((s, i) => <li key={i} className="flex gap-4 border-t border-line py-3"><span className="tnum w-7 shrink-0 text-[21px] font-semibold leading-none text-ink">{s.count}</span><div className="min-w-0"><p className="text-[14.5px] leading-snug text-ink">{s.headline}</p><p className="mt-1 flex flex-wrap items-center gap-x-3 text-[13px] text-ink-3"><DirectionTag value={s.direction} /><span>{s.event}</span>{s.entities.length > 0 && <span>{s.entities.slice(0, 3).join(', ')}</span>}</p></div></li>)}</ol>
        <p className="mt-2 text-[13px] text-ink-3">The number counts reports, including near-duplicates that were merged.</p>
      </Panel>
    </div>
    <div className="mt-4"><Analyser /></div>
    <Section title="What the feed is about">
      <div className="grid gap-4 xl:grid-cols-3">
        <Figure title="Tone against price effect" note="Each dot is a headline" height={300} deps={[n]} build={() => { const axis: Record<string, number> = { Negative: 0, Neutral: 1, Positive: 2 }; const jitter = (i: number, k: number) => ((Math.abs(Math.sin(i * 12.9898 + k * 78.233)) * 43758.5453) % 1 - 0.5) * 0.6
          const o = scatter({ xName: 'Tone of the words (FinBERT)', yName: 'Effect on crude', groups: (['Bullish', 'Neutral', 'Bearish'] as Direction[]).map((d, y) => ({ name: d, colour: COLOUR[d], size: 9, points: n.headlines.flatMap((h, i) => (h.direction === d ? [[(axis[h.sentiment] ?? 1) + jitter(i, 1), 2 - y + jitter(i, 2), i]] : [])) })), tipFor: (p) => [{ name: n.headlines[p[2]].title, value: '' }] })
          return { ...o, legend: { show: false }, grid: { ...o.grid, top: 12, left: 30 }, xAxis: { ...o.xAxis, min: -0.5, max: 2.5, interval: 0.5, splitLine: { show: false }, axisLabel: { formatter: (v: number) => ['Negative', 'Neutral', 'Positive'][v] ?? '' } }, yAxis: { ...o.yAxis, nameGap: 58, min: -0.5, max: 2.5, interval: 0.5, splitLine: { show: false }, axisLabel: { formatter: (v: number) => ['Bearish', 'Neutral', 'Bullish'][v] ?? '' } } } }}
          table={() => ({ columns: ['Headline', 'Tone', 'Effect on crude'], rows: n.headlines.map((h) => [h.title, h.sentiment, h.direction]) })} read="Dots at top left are the interesting ones: grim news that supports the oil price. Position inside a cell is random." />
        <Figure title="Kinds of event" note="Number of headlines, click to filter the list" height={300} deps={[n]} build={() => bars({ x: count(n.events).map((e) => e[0]), series: [{ name: 'Headlines', values: count(n.events).map((e) => e[1]), colour: C.forecast }], horizontal: true, labels: true, digits: 0 })} onClick={(p) => { setEvent(event === p.name ? '' : p.name); document.getElementById('feed')?.scrollIntoView({ behavior: 'smooth' }) }}
          table={() => ({ columns: ['Event', 'Headlines'], rows: Object.entries(n.events) })} read="The event type decides severity. A closed shipping lane scores higher than a price recap." />
        <Figure title="Places and organisations" note="Mentions, coloured by average risk" height={300} deps={[n]} build={() => { const top = n.places.slice(0, 9); return bars({ x: top.map((p) => p.name), series: [{ name: 'Mentions', values: top.map((p) => p.count), colours: top.map((p) => (p.risk >= 0.6 ? C.down : p.risk >= 0.4 ? C.scenario : C.forecast)) }], horizontal: true, labels: true, digits: 0, foot: (i) => `Average risk ${num(top[i].risk)}` }) }}
          table={() => ({ columns: ['Name', 'Mentions', 'Average risk'], rows: n.places.map((p) => [p.name, p.count, p.risk]) })} read="Blue is below 0.40, amber 0.40 to 0.60, red above." />
      </div>
    </Section>
    <Section title="All headlines" className="scroll-mt-20" actions={<div className="flex flex-wrap items-center gap-3"><div className="relative"><Icon name="search" size={16} className="absolute left-3 top-1/2 -translate-y-1/2 text-ink-3" /><input aria-label="Search headlines" className="field !min-h-9 !w-52 !py-1.5 !pl-9" value={query} onChange={(e) => setQuery(e.target.value)} placeholder="Search" /></div>
      <Segmented label="Effect" value={filter} onChange={setFilter} options={(['All', 'Bullish', 'Neutral', 'Bearish'] as const).map((v) => ({ value: v, label: v }))} /><Segmented label="Order" value={order} onChange={setOrder} options={[{ value: 'newest', label: 'Newest' }, { value: 'risk', label: 'Riskiest' }]} /></div>}>
      <div id="feed" className="panel scroll-mt-20 px-5 py-1">
        {event && <button onClick={() => setEvent('')} className="mt-3 inline-flex items-center gap-2 rounded-md bg-hover px-3 py-1 text-[13px] text-ink">{event}<Icon name="close" size={13} /></button>}
        <ul>{shown.map((h) => <Row key={h.title} h={h} />)}</ul>
        {!shown.length && <p className="py-10 text-center">No headline matches. <button className="link" onClick={() => { setFilter('All'); setEvent(''); setQuery('') }}>Clear the filters</button></p>}
        {list.length > 12 && <button className="btn my-3 w-full" onClick={() => setAll(!all)}>{all ? 'Show fewer' : `Show all ${list.length}`}</button>}
      </div>
      <p className="mt-3 text-[13px] text-ink-3">Headlines come from Google News searches on oil, OPEC, energy conflict and Indian fuel. About a third of labelled test headlines are misread, so check the source. <Go to="/lab?tab=news">How the reader was tested</Go></p>
    </Section>
  </>)
}

export default function News() {
  const n = useApi<Feed>('news', 'news')
  return <Page title="News risk" intro="What the oil headlines say, how risky they sound and which way they are likely to push the price."><Load from={n} height={480}>{(d) => <Body n={d} />}</Load></Page>
}
