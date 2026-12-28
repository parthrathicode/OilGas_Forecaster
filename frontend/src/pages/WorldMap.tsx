import { geoNaturalEarth1 } from 'd3-geo'
import type { FeatureCollection } from 'geojson'
import { AnimatePresence, motion, useReducedMotion } from 'motion/react'
import { useEffect, useMemo, useState } from 'react'
import { feature } from 'topojson-client'
import { echarts } from '../charts/engine'
import { Figure } from '../charts/Figure'
import { bars, lines, tip, type Option } from '../charts/options'
import { loadWorld } from '../components/Globe'
import { Icon } from '../components/Icons'
import { cx, Failure, Load, Page, Section, Segmented, Skeleton, Switch } from '../components/ui'
import { useApi } from '../lib/api'
import { num, pct } from '../lib/format'
import { C, pick } from '../lib/palette'
import type { WorldMap as Data } from '../lib/types'

const NAMES: Record<string, string> = { 'United States of America': 'United States', UAE: 'United Arab Emirates' }
const short = (n: string) => NAMES[n] ?? n
const HOME: Record<string, [number, number]> = { Russia: [60, 60], Iraq: [44, 33], 'Saudi Arabia': [45, 24], 'United Arab Emirates': [54.3, 24], Brazil: [-51, -10], India: [79, 22], China: [104, 35], Japan: [138, 37], 'United States': [-98, 39] }
type Focus = { kind: 'country' | 'chokepoint' | 'news' | 'route'; name: string }
const projection = geoNaturalEarth1()

export function useWorld() {
  const [state, setState] = useState<'loading' | 'ready' | 'failed'>(echarts.getMap('world') ? 'ready' : 'loading')
  useEffect(() => {
    if (state !== 'loading') return
    loadWorld().then((t) => {
      const shapes = feature(t, t.objects.ne_ind as never) as unknown as FeatureCollection
      echarts.registerMap('world', { type: 'FeatureCollection', features: shapes.features.filter((f) => f.properties?.NAME !== 'Antarctica') } as never)
      setState('ready')
    }).catch(() => setState('failed'))
  }, [state])
  return { state, retry: () => setState('loading') }
}

export function mapOption(d: Data, quarter: number, show: Record<'producers' | 'importers' | 'routes' | 'chokepoints' | 'news' | 'india', boolean>, still: boolean, focus?: Focus | null): Option {
  const output = Object.fromEntries(Object.entries(d.producers.items).map(([k, v]) => [short(k), v])), india = 'India'
  const tone = (v: number) => pick(['#1f3a68', '#274e92', '#2f62bd', '#3e7bfa'], ['#bcd2fb', '#93b5f7', '#6394f2', '#2f6bea'])[v > 8 ? 3 : v > 4 ? 2 : v > 2.5 ? 1 : 0]
  const regions = [...(show.producers ? Object.entries(output).map(([name, v]) => ({ name, itemStyle: { areaColor: tone(v) } })) : []), { name: india, itemStyle: { areaColor: C.india } }, ...(focus?.kind === 'country' && focus.name !== india ? [{ name: focus.name, itemStyle: { areaColor: show.producers && output[focus.name] ? tone(output[focus.name]) : C.lineStrong, borderColor: C.ink, borderWidth: 1.4 } }] : [])]
  const point = (extra: Option) => ({ type: 'scatter', coordinateSystem: 'geo', ...extra })
  const routes = d.routes.filter((r) => (show.routes ? true : show.india && r.india))
  return {
    geo: { map: 'world', nameProperty: 'NAME', roam: true, scaleLimit: { min: 1, max: 9 }, projection: { project: (p: [number, number]) => projection(p), unproject: (p: [number, number]) => projection.invert!(p) }, left: 0, right: 0, top: 'middle', zoom: innerWidth < 700 ? 2.1 : 1.17, center: projection(innerWidth < 700 ? [58, 22] : [14, 17]),
      itemStyle: { areaColor: pick('#1a2431', '#dfe6ee'), borderColor: pick('#0b1119', '#ffffff'), borderWidth: 0.7 }, emphasis: { label: { show: false }, itemStyle: { areaColor: pick('#34465c', '#c1ccd9') } }, select: { disabled: true }, regions, tooltip: { show: true } },
    tooltip: { formatter: (p: Option) => {
      if (p.componentType === 'geo') { const v = output[p.name]; return tip(p.name, v ? [{ name: 'Crude output', value: `${num(v, 1)} mb/d` }] : []) }
      return p.data?.tip ?? '' } },
    series: [
      { id: 'routes', type: 'lines', coordinateSystem: 'geo', polyline: true, z: 3, silent: false, effect: { show: !still, period: 9, trailLength: 0, symbol: 'circle', symbolSize: 3.4, color: C.ink }, lineStyle: { width: 1.5, opacity: 0.62 },
        data: routes.map((r) => ({ name: r.name, kind: 'route', coords: r.path, lineStyle: { color: r.india ? C.tealInk : C.ink3, width: focus?.name === r.name ? 3 : 1.5 }, tip: tip(r.name, [], `Passes ${r.through}`) })) },
      point({ id: 'importers', z: 4, data: show.importers ? Object.entries(d.importers.items).map(([k, v]) => ({ name: short(k), kind: 'country', value: [...HOME[short(k)], v], symbol: 'rect', symbolSize: [9, v * 5], symbolOffset: [0, '-50%'], itemStyle: { color: C.legacy }, tip: tip(short(k), [{ name: 'Crude imports', value: `${num(v, 1)} mb/d` }]), label: { show: true, position: 'top', formatter: num(v, 1), color: C.ink, fontSize: 11.5 } })) : [] }),
      point({ id: 'suppliers', z: 4, data: show.india ? d.suppliers.items.map((s) => ({ name: short(s.country), kind: 'country', value: [...HOME[short(s.country)], s.mbd], symbolSize: 10 + Math.sqrt(s.mbd) * 15, itemStyle: { color: 'rgba(24,169,153,.4)', borderColor: C.tealInk, borderWidth: 1.5 }, tip: tip(short(s.country), [{ name: 'Sold to India', value: `${num(s.mbd, 2)} mb/d` }, { name: 'Share', value: pct((s.mbd / d.suppliers.total_mbd) * 100, 0) }], d.suppliers.period), label: { show: true, formatter: pct((s.mbd / d.suppliers.total_mbd) * 100, 0), color: C.ink, fontSize: 11.5 } })) : [] }),
      point({ id: 'chokepoints', z: 6, data: show.chokepoints ? d.chokepoints.items.map((c) => { const v = c.flow[quarter], lost = v / c.flow[0] < 0.7; return { name: c.name, kind: 'chokepoint', value: [c.lon, c.lat, v], symbolSize: 8 + Math.sqrt(v) * 6.5, itemStyle: { color: lost ? 'rgba(208,138,30,.32)' : 'rgba(143,180,255,.24)', borderColor: lost ? C.amberInk : pick('#cfe0ff', '#1f56c9'), borderWidth: focus?.name === c.name ? 3 : 1.5 }, tip: tip(c.name, [{ name: d.chokepoints.quarters[quarter], value: `${num(v, 1)} mb/d` }], c.role), label: { show: true, position: 'right', formatter: c.name.replace('Strait of ', '').replace(' and SUMED', '').replace('Cape of Good Hope', 'The Cape'), color: C.ink, fontSize: 12, textBorderColor: pick('#0b1119', '#ffffff'), textBorderWidth: 3 } } }) : [] }),
      point({ id: 'news', z: 7, data: show.news ? d.news.filter((p) => p.lon !== null).map((p) => ({ name: p.name, kind: 'news', value: [p.lon, p.lat, p.count], symbol: 'diamond', symbolSize: 9 + Math.sqrt(p.count) * 4, itemStyle: { color: p.risk >= 0.6 ? C.down : p.risk >= 0.4 ? C.amberInk : C.blueInk, borderColor: pick('#0b1119', '#ffffff'), borderWidth: 1.2 }, tip: tip(p.name, [{ name: 'Headlines', value: String(p.count) }, { name: 'Average risk', value: num(p.risk) }], p.headlines[0]) })) : [] }),
    ],
  }
}

function Detail({ d, focus, quarter, close }: { d: Data; focus: Focus; quarter: number; close: () => void }) {
  const choke = d.chokepoints.items.find((c) => c.name === focus.name), route = d.routes.find((r) => r.name === focus.name)
  const key = Object.keys(d.producers.items).find((k) => short(k) === focus.name) ?? focus.name, output = d.producers.items[key], imports = Object.entries(d.importers.items).find(([k]) => short(k) === focus.name)?.[1]
  const supplier = d.suppliers.items.find((s) => short(s.country) === focus.name), note = d.country_notes[key], news = d.news.find((p) => p.name === focus.name || (p.country && short(p.country) === focus.name))
  const facts: [string, string][] = [...(output ? [[`Crude output, ${d.producers.year}`, `${num(output, 2)} mb/d`] as [string, string]] : []), ...(imports ? [['Crude imports', `${num(imports, 1)} mb/d`] as [string, string]] : []), ...(supplier ? [['Sold to India', `${num(supplier.mbd, 2)} mb/d (${pct((supplier.mbd / d.suppliers.total_mbd) * 100, 0)})`] as [string, string]] : []), ...(choke ? [[`Oil flow, ${d.chokepoints.quarters[quarter]}`, `${num(choke.flow[quarter], 1)} mb/d`] as [string, string], ['Share of world supply', pct((choke.flow[quarter] / d.world_supply_mbd.value) * 100, 0)] as [string, string]] : [])]
  return (
    <motion.aside key={focus.name} initial={{ opacity: 0, x: 16 }} animate={{ opacity: 1, x: 0 }} exit={{ opacity: 0, x: 16 }} transition={{ duration: 0.25 }} aria-live="polite" className="panel p-5">
      <div className="flex items-start justify-between gap-3"><h3 className="text-[16.5px]">{focus.name}</h3><button className="icon-btn -mr-1.5 -mt-1.5" aria-label="Close details" onClick={close}><Icon name="close" size={16} /></button></div>
      {(choke?.role || note || route) && <p className="mt-1 text-[14px]">{choke?.role ?? note ?? `Passes ${route?.through}.`}</p>}
      {facts.length > 0 && <dl className="mt-3 grid gap-1.5 text-[13.5px]">{facts.map(([k, v]) => <div key={k} className="flex justify-between gap-4"><dt className="text-ink-3">{k}</dt><dd className="tnum font-medium text-ink">{v}</dd></div>)}</dl>}
      {choke && <div className="mt-3 flex h-16 items-end gap-1.5" aria-hidden="true">{choke.flow.map((v, i) => <div key={i} className="flex-1 text-center text-[11px] text-ink-3"><div className="mb-1 rounded-t-[3px] transition-colors" style={{ height: `${(v / Math.max(...choke.flow)) * 44}px`, background: i === quarter ? C.forecast : C.lineStrong }} />{d.chokepoints.quarters[i]}</div>)}</div>}
      {news && <><h4 className="mt-4 text-[13.5px]">{d.news_live ? 'In the news now' : 'In the stored news'}</h4><ul className="mt-1 grid gap-1.5 text-[13.5px]">{news.headlines.slice(0, 3).map((h) => <li key={h} className="border-l-2 border-line-strong pl-2.5 leading-snug">{h}</li>)}</ul></>}
      {!facts.length && !note && !choke && !news && !route && <p className="mt-1 text-[14px]">No oil data is held for this country.</p>}
    </motion.aside>
  )
}

function Body({ d }: { d: Data }) {
  const world = useWorld()
  const still = Boolean(useReducedMotion())
  const [quarter, setQuarter] = useState(d.chokepoints.quarters.length - 1)
  const [playing, setPlaying] = useState(false)
  const [show, setShow] = useState({ producers: true, importers: false, routes: true, chokepoints: true, news: true, india: false })
  const [focus, setFocus] = useState<Focus | null>({ kind: 'chokepoint', name: 'Strait of Hormuz' })
  const quarters = d.chokepoints.quarters
  useEffect(() => { if (!playing) return; const t = setInterval(() => setQuarter((q) => { if (q >= quarters.length - 1) { setPlaying(false); return q } return q + 1 }), 1100); return () => clearInterval(t) }, [playing, quarters.length])
  const layers = [['producers', 'Producers', C.forecast], ['importers', 'Importers', C.legacy], ['routes', 'Shipping routes', C.ink3], ['chokepoints', 'Chokepoints', pick('#cfe0ff', '#1f56c9')], ['news', 'News events', C.amberInk], ['india', 'India\u2019s suppliers', C.tealInk]] as const
  const table = useMemo(() => () => ({ columns: ['Chokepoint', ...quarters], rows: d.chokepoints.items.map((c) => [c.name, ...c.flow]) }), [d, quarters])
  if (world.state === 'failed') return <Failure message="The map outline could not be loaded." retry={world.retry} />
  if (world.state === 'loading') return <Skeleton className="h-[620px]" />
  return (<>
    <div className={cx('grid items-start gap-4', focus && 'lg:grid-cols-[minmax(0,1fr)_290px]')}>
      <Figure title="Where oil is made, moved and at risk" note="Click a country, strait or marker. Scroll to zoom, drag to move." height={innerWidth < 700 ? 340 : 540} deps={[d, quarter, show, focus, still]} build={() => mapOption(d, quarter, show, still, focus)} table={table}
        onClick={(p) => { if (p.name) setFocus({ kind: p.componentType === 'geo' ? 'country' : p.data?.kind ?? 'country', name: p.name }) }}
        actions={<div className="flex max-w-full flex-wrap items-center gap-2"><button className="btn !min-h-9 !px-3" onClick={() => { setQuarter(0); setPlaying(true) }} disabled={playing}><Icon name="play" size={14} />Replay flows</button><Segmented label="Quarter for strait flows" value={String(quarter)} onChange={(v) => { setPlaying(false); setQuarter(Number(v)) }} options={quarters.map((q, i) => ({ value: String(i), label: q }))} /></div>}>
        <div className="mt-3 flex flex-wrap gap-x-6 gap-y-1.5">{layers.map(([key, label, colour]) => <Switch key={key} checked={show[key]} onChange={(v) => setShow({ ...show, [key]: v })} label={<span className="inline-flex items-center gap-2"><span className="h-2.5 w-2.5 rounded-[2px]" style={{ background: colour }} />{label}</span>} />)}</div>
      </Figure>
      <AnimatePresence mode="wait">{focus && <Detail d={d} focus={focus} quarter={quarter} close={() => setFocus(null)} />}</AnimatePresence>
    </div>
    <dl className="mt-3 grid gap-x-8 gap-y-1 text-[13px] text-ink-3 md:grid-cols-3">
      <div><dt className="inline font-medium text-ink-2">{d.news_live ? 'Live: ' : 'Stored: '}</dt><dd className="inline">news markers, from the scored headline feed.</dd></div>
      <div><dt className="inline font-medium text-ink-2">Dated: </dt><dd className="inline">flows to {quarters.at(-1)} ({d.chokepoints.source}), output for {d.producers.year}, suppliers for {d.suppliers.period}.</dd></div>
      <div><dt className="inline font-medium text-ink-2">Schematic: </dt><dd className="inline">{d.routes_note} Borders follow the Indian depiction.</dd></div></dl>
    <Section title="The straits over time" intro="Quarterly oil flow. The 2026 conflict is visible in one line.">
      <div className="grid gap-4 xl:grid-cols-2">
        <Figure title="Oil flow through the four busiest straits" note="Million barrels a day, crude and products" height={320} deps={[d]} build={() => lines({ x: quarters, isDate: false, unit: 'mb/d', digits: 1, min: 0, series: d.chokepoints.items.slice(0, 4).map((c, i) => ({ name: c.name.replace('Strait of ', '').replace(' Canal', ''), values: c.flow, colour: [C.neutral, C.scenario, C.india, C.legacy][i], width: i === 1 ? 3 : 1.8 })) })} table={table}
          read="Hormuz lost three quarters of its flow between 4Q25 and 2Q26. Part of the oil moved to Red Sea ports, which is why Bab el-Mandeb rose at the same time." />
        <Figure title="Who sells crude to India" note={`${d.suppliers.period}, million barrels a day of ${d.suppliers.total_mbd}`} height={320} deps={[d]} build={() => bars({ x: d.suppliers.items.map((s) => s.country), series: [{ name: 'Sold to India', values: d.suppliers.items.map((s) => s.mbd), colour: C.india }], horizontal: true, labels: true, digits: 2, unit: '' })} table={() => ({ columns: ['Country', 'mb/d'], rows: d.suppliers.items.map((s) => [s.country, s.mbd]) })}
          read={`Iraq, Saudi Arabia and the UAE ship mainly through Hormuz and make up ${pct((d.suppliers.items.filter((s) => ['Iraq', 'Saudi Arabia', 'UAE'].includes(s.country)).reduce((a, s) => a + s.mbd, 0) / d.suppliers.total_mbd) * 100, 0)} of supplies. Source: ${d.suppliers.source}.`} />
      </div>
    </Section>
  </>)
}

export default function WorldMap() {
  const d = useApi<Data>('map')
  return <Page title="World map" intro="Producers, buyers, sea lanes and the straits between them, with today's news placed where it happens."><Load from={d} height={620}>{(m) => <Body d={m} />}</Load></Page>
}
