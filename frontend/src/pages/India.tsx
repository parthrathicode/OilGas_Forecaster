import { useMemo, useState } from 'react'
import { Figure } from '../charts/Figure'
import { bars, dates, eventLines, fan, heat, lines, tip, type Option } from '../charts/options'
import { Counter, Load, Page, Panel, Section, Segmented, Slider, StatRow } from '../components/ui'
import { useApi } from '../lib/api'
import { day, inr, num, pct, usd } from '../lib/format'
import { C } from '../lib/palette'
import type { Breakdown, Fuel, IndiaData } from '../lib/types'

const PARTS = ['Crude cost', 'Refining, freight & margin', 'Central excise', 'Dealer commission', 'State VAT'] as const
const PART_COLOUR = [C.ink2, C.forecast, C.scenario, C.legacy, C.india]
const FUEL: { value: Fuel; label: string }[] = [{ value: 'petrol', label: 'Petrol' }, { value: 'diesel', label: 'Diesel' }]
const LITRES = 158.987

export function waterfall(b: Breakdown): Option {
  let sum = 0
  const starts = PARTS.map((p) => { const s = b[p] < 0 ? sum + b[p] : sum; sum += b[p]; return s })
  const o = bars({ x: [...PARTS, 'Price'], series: [{ name: 'Rupees a litre', values: [...PARTS.map((p) => Math.abs(b[p])), b.total], colours: [...PART_COLOUR, C.ink] }], unit: '₹', digits: 2, labels: true, min: 0 })
  return { ...o, xAxis: { ...o.xAxis, axisLabel: { ...o.xAxis.axisLabel, interval: 0, width: 92, overflow: 'break', hideOverlap: false } }, tooltip: { ...o.tooltip, formatter: (p: Option[]) => { const i = p[0].dataIndex, v = i < 5 ? b[PARTS[i]] : b.total; return tip(i < 5 ? PARTS[i] : 'Price', [{ name: 'Rupees a litre', value: inr(v) }, { name: 'Share', value: pct((v / b.total) * 100) }]) } },
    series: [{ id: 'base', name: 'base', type: 'bar', stack: 'w', silent: true, itemStyle: { color: 'transparent' }, data: [...starts, 0], barMaxWidth: 54 }, { ...o.series[0], stack: 'w', barMaxWidth: 54, label: { show: true, color: C.ink, fontSize: 12.5, position: 'top', formatter: (p: Option) => { const v = p.dataIndex < 5 ? b[PARTS[p.dataIndex]] : b.total; return inr(v) } }, data: o.series[0].data.map((d: Option) => ({ value: d.value, itemStyle: { ...d.itemStyle, borderRadius: 2 } })) }] }
}

export function sankey(b: Breakdown, fuel: string): Option {
  const node = (name: string, color: string) => ({ name, itemStyle: { color, borderWidth: 0 } }), margin = b['Refining, freight & margin']
  const links: [string, string, number][] = [['You pay', 'Oil company', b['Crude cost'] + margin], ['You pay', 'Government', b['Central excise'] + b['State VAT']], ['You pay', 'Dealer', b['Dealer commission']], ['Oil company', 'Crude producers', b['Crude cost']], ['Oil company', 'Refining and freight', margin], ['Government', 'Union excise', b['Central excise']], ['Government', 'Delhi VAT', b['State VAT']]]
  return { tooltip: { formatter: (p: Option) => tip(p.dataType === 'edge' ? `${p.data.source} to ${p.data.target}` : p.name, [{ name: `Rupees a litre of ${fuel}`, value: inr(p.value) }]) },
    series: [{ id: 'sankey', type: 'sankey', left: 4, right: 186, top: 8, bottom: 8, nodeWidth: 12, nodeGap: 16, draggable: false, emphasis: { focus: 'adjacency' }, lineStyle: { color: 'source', opacity: 0.28, curveness: 0.5 }, label: { color: C.ink, fontSize: 12.5, formatter: (p: Option) => `${p.name}  ${inr(p.value)}` },
      data: [node('You pay', C.ink2), node('Oil company', C.forecast), node('Government', C.scenario), node('Dealer', C.legacy), node('Crude producers', C.ink3), node('Refining and freight', C.forecast), node('Union excise', C.scenario), node('Delhi VAT', C.india)], links: links.filter((l) => l[2] > 0).map(([source, target, value]) => ({ source, target, value })) }] }
}

export function Calculator({ d }: { d: IndiaData }) {
  const [fuel, setFuel] = useState<Fuel>('petrol')
  const [basket, setBasket] = useState(Math.round(d.base.basket * 2) / 2)
  const [fx, setFx] = useState(Math.round(d.base.fx * 4) / 4)
  const [excise, setExcise] = useState(d.params.petrol.excise)
  const [vat, setVat] = useState(d.params.petrol.vat_rate * 100)
  const [km, setKm] = useState(900)
  const [mileage, setMileage] = useState(16)
  const p = d.params[fuel]
  const choose = (f: Fuel) => { setFuel(f); setExcise(d.params[f].excise); setVat(d.params[f].vat_rate * 100) }
  const crude = (basket * fx) / d.litres_per_barrel, before = crude + p.processing + excise + p.dealer, tax = before * (vat / 100) + p.cess * (1 + vat / 100), total = before + tax, usual = d.linked[`estimated_${fuel}_inr`]
  const litres = km / mileage
  const row = (label: string, v: number, colour: string) => <div className="grid grid-cols-[150px_1fr_58px] items-center gap-3 text-[13.5px]"><span>{label}</span><span className="h-2.5 rounded-[3px] bg-line"><span className="block h-full rounded-[3px] transition-[width] duration-300" style={{ width: `${Math.min(100, Math.max(0, (v / total) * 100))}%`, background: colour }} /></span><span className="tnum text-right text-ink">{inr(v)}</span></div>
  return (
    <Panel title="Fuel price calculator" note="Full pass-through of your crude price and taxes to a Delhi pump" actions={<Segmented label="Fuel" value={fuel} onChange={choose} options={FUEL} />}>
      <div className="grid gap-x-12 gap-y-6 lg:grid-cols-2">
        <div className="grid content-start gap-3.5">
          <Slider label="Indian crude basket" value={basket} min={30} max={180} step={0.5} onChange={setBasket} format={(v) => `${usd(v, 1)} a barrel`} /><Slider label="USD/INR" value={fx} min={75} max={120} step={0.25} onChange={setFx} format={(v) => inr(v)} />
          <Slider label="Central excise" value={excise} min={0} max={35} step={0.1} onChange={setExcise} format={(v) => `${inr(v)} a litre`} /><Slider label="State VAT" value={vat} min={0} max={35} step={0.05} onChange={setVat} format={(v) => pct(v, 2)} />
          <Slider label="Distance driven" value={km} min={100} max={4000} step={50} onChange={setKm} format={(v) => `${num(v, 0)} km a month`} /><Slider label="Mileage" value={mileage} min={5} max={70} step={1} onChange={setMileage} format={(v) => `${v} km a litre`} />
        </div>
        <div aria-live="polite">
          <p className="text-[13px] text-ink-3">One litre of {fuel}</p><p className="text-[44px] font-semibold leading-none tracking-[-0.035em] text-ink"><Counter value={total} format={inr} /></p>
          <p className="mt-2 text-[14px]">{Math.abs(total - usual) < 0.4 ? 'About the same as today\u2019s market-linked estimate.' : `${inr(Math.abs(total - usual))} ${total > usual ? 'above' : 'below'} today\u2019s market-linked estimate of ${inr(usual)}.`} The pump price is {inr(p.retail)}.</p>
          <div className="mt-5 grid gap-2">{row('Crude oil', crude, PART_COLOUR[0])}{row('Refining and freight', p.processing, PART_COLOUR[1])}{row('Central excise', excise, PART_COLOUR[2])}{row('Dealer commission', p.dealer, PART_COLOUR[3])}{row('State VAT', tax, PART_COLOUR[4])}</div>
          <dl className="mt-5 grid grid-cols-2 gap-4 border-t border-line pt-4"><div><dt className="text-[13px] text-ink-3">Your fuel, a month</dt><dd className="tnum text-[21px] font-semibold text-ink">{inr(litres * total, 0)}</dd></div><div><dt className="text-[13px] text-ink-3">Extra for each $10 on crude</dt><dd className="tnum text-[21px] font-semibold text-ink">{inr(litres * ((10 * fx) / LITRES) * (1 + vat / 100), 0)}</dd></div></dl>
        </div>
      </div>
    </Panel>
  )
}

function FuelForecast({ d, fuel }: { d: IndiaData; fuel: Fuel }) {
  const v = d.outlook[fuel], [low, median, high] = v.at(-1)!, name = fuel === 'petrol' ? 'Petrol' : 'Diesel'
  return <Figure title={`${name} forecast, next 30 trading days`} note="Rupees a litre in Delhi if crude is fully passed on" height={340} deps={[d, fuel]}
    build={() => fan({ history: { date: d.linked_history.date, price: d.linked_history[fuel], predicted: d.linked_history.predicted[fuel] }, dates: d.outlook.date, path: d.outlook.projected[fuel], predictedColour: C.forecast, median: v.map((r) => r[1]), lo80: v.map((r) => r[0]), hi80: v.map((r) => r[2]), unit: '₹', colour: C.india, historyName: 'Estimate so far', lines: [{ name: 'Pump price today', values: d.outlook.date.map(() => d.pump[fuel].total), colour: C.ink3, dash: true, from: d.pump[fuel].total }] })}
    table={() => ({ columns: ['Date', 'Simulated path', '80% low', 'Median', '80% high'], rows: d.outlook.date.map((x, i) => [x, d.outlook.projected[fuel][i], ...v[i]]) })}
    read={<><b className="font-medium text-ink">{inr(median)} on {day(d.outlook.date.at(-1))}</b>, 80% range {inr(low)} to {inr(high)}. The pump charges {inr(d.pump[fuel].total)} today.</>} />
}

function Body({ d }: { d: IndiaData }) {
  const [fuel, setFuel] = useState<Fuel>('petrol')
  const [basis, setBasis] = useState<'pump' | 'linked'>('pump')
  const b = basis === 'pump' ? d.pump[fuel] : d.linked.breakdown[fuel], ref = d.reference, step = d.passthrough
  const history = ref.history.rows, years = history.map((r) => r[0])
  const grid = d.heatmap[fuel], flat = useMemo(() => grid.flat(), [grid])
  const picker = <Segmented label="Fuel" value={fuel} onChange={setFuel} options={FUEL} />
  const taxes = d.pump.petrol['Central excise'] + d.pump.petrol['State VAT']
  return (<>
    <StatRow items={[
      { label: 'Indian crude basket', value: <Counter value={d.base.basket} format={usd} />, note: `estimate from Brent, ${inr(d.linked.crude_inr_per_litre)} a litre` }, { label: 'Petrol at a Delhi pump', value: inr(d.pump.petrol.total), note: `diesel ${inr(d.pump.diesel.total)}` },
      { label: 'Petrol if fully passed through', value: <Counter value={d.linked.estimated_petrol_inr} format={inr} />, note: `diesel ${inr(d.linked.estimated_diesel_inr)}, estimate` }, { label: 'Crude import bill', value: <Counter value={d.bill.inr_lakh_crore} format={(v) => `₹${num(v, 1)} lakh cr`} />, note: `${usd(d.bill.usd_billion, 0)} bn a year at today\u2019s price` } ]} />
    <p className="mt-3 text-[13.5px]">Pump prices are set by the oil companies and last changed on {day(ref.revisions_2026.at(-1)!.date)}. The estimate shows what today&apos;s crude and rupee would justify, so the gap is the companies&apos; current cushion or loss.</p>

    <Section title="Petrol and diesel, next 30 trading days" intro="The crude forecast turned into rupees at today's exchange rate and taxes. Oil companies decide when the pump price moves, so this is the price the market would justify, not the date of the next revision. The line ahead is one simulated route. A moving rupee would widen the range.">
      <div className="grid gap-4 xl:grid-cols-2"><FuelForecast d={d} fuel="petrol" /><FuelForecast d={d} fuel="diesel" /></div>
    </Section>

    <Section title="What a litre pays for" actions={<div className="flex flex-wrap gap-3">{picker}<Segmented label="Price basis" value={basis} onChange={setBasis} options={[{ value: 'pump', label: 'Pump price' }, { value: 'linked', label: 'Market-linked' }]} /></div>}>
      <div className="grid gap-4 xl:grid-cols-[minmax(0,1.25fr)_minmax(0,1fr)]">
        <Figure title="Build-up of the price" note={`Rupees a litre, Delhi, ${basis === 'pump' ? `published price confirmed ${day(ref.pump.confirmed)}` : 'estimate with full pass-through'}`} height={350} deps={[b]} build={() => waterfall(b)} table={() => ({ columns: ['Part', 'Rupees a litre', 'Share %'], rows: [...PARTS.map((p) => [p, b[p], (b[p] / b.total) * 100]), ['Price', b.total, 100]] })}
          read={`Taxes take ${pct((taxes / d.pump.petrol.total) * 100, 0)} of the pump price of petrol. "Refining, freight and margin" is what remains after crude, taxes and commission, so it absorbs any delay between crude and pump prices.`} />
        <Figure title="Where the money goes" note={`One litre of ${fuel}`} height={350} deps={[b, fuel]} build={() => sankey(b, fuel)} table={() => ({ columns: ['Part', 'Rupees a litre'], rows: PARTS.map((p) => [p, b[p]]) })} read="The same split followed from the buyer to whoever finally receives it." />
      </div>
    </Section>

    <Section title="Try your own numbers"><Calculator d={d} /></Section>

    <Section title="Two prices India cannot set" intro="Crude is priced in dollars, so the barrel and the rupee both matter." actions={picker}>
      <div className="grid gap-4">
        <Figure title={`${fuel === 'petrol' ? 'Petrol' : 'Diesel'} for every mix of crude and rupee`} note="Rupees a litre with full pass-through" height={370} deps={[grid]} build={() => heat({ x: d.heatmap.basket.map((v) => `$${v}`), y: d.heatmap.fx.map((v) => `₹${v}`), values: grid, kind: 'sequential', min: Math.min(...flat), max: Math.max(...flat), format: (v) => num(v, 0), xName: 'Indian basket, dollars a barrel', yName: 'Rupees per dollar', mark: { x: d.heatmap.basket.reduce((a, v, i) => (Math.abs(v - d.base.basket) < Math.abs(d.heatmap.basket[a] - d.base.basket) ? i : a), 0), y: d.heatmap.fx.reduce((a, v, i) => (Math.abs(v - d.base.fx) < Math.abs(d.heatmap.fx[a] - d.base.fx) ? i : a), 0) } })}
          table={() => ({ columns: ['Rupees per dollar', ...d.heatmap.basket.map((v) => `$${v}`)], rows: d.heatmap.fx.map((v, i) => [v, ...grid[i]]) })} read={`The outlined cell is closest to today. Each $1 on the barrel is worth ${inr(step[fuel].per_usd)} a litre and each ₹1 on the dollar ${inr(step[fuel].per_inr)}.`} />
      </div>
    </Section>

    <Section title="Crude and the pump since 2013" intro="Yearly averages for Delhi. Cheaper crude seldom reached the pump in full, because taxes were raised.">
      <div className="grid gap-4 xl:grid-cols-2">
        <Figure title="A litre of crude against a litre of fuel" note="Rupees, financial years" height={330} deps={[d]} build={() => lines({ x: years, isDate: false, unit: '₹', min: 0, series: [{ name: 'Petrol', values: history.map((r) => r[4]), colour: C.scenario }, { name: 'Diesel', values: history.map((r) => r[5]), colour: C.india }, { name: 'Crude', values: history.map((r) => r[3]), colour: C.observed }] })} table={() => ({ columns: ref.history.columns, rows: history })}
          read="In 2020-21 crude cost about half of what it did in 2013-14, yet petrol was dearer than in any earlier year shown, because excise had been raised to ₹32.98 a litre." />
        <Figure title="Share of the petrol price that is not crude" note="Refining, margins and taxes, percent" height={330} deps={[d]} build={() => bars({ x: years, series: [{ name: 'Not crude', values: history.map((r) => (1 - r[3] / r[4]) * 100), colour: C.scenario }], unit: '%', digits: 0, min: 0, max: 100 })} table={() => ({ columns: ['Year', 'Not crude %'], rows: history.map((r) => [r[0], (1 - r[3] / r[4]) * 100]) })} read="The higher the bar, the less a drop in crude can lower the pump price." />
        <Figure title="Pump prices in 2026" note="Delhi, rupees a litre, by date of revision" height={280} deps={[d]} build={() => { const r = [...ref.revisions_2026, { ...ref.revisions_2026.at(-1)!, date: ref.pump.confirmed }]; const x = r.map((v) => v.date); const o = lines({ x, isDate: true, unit: '₹', series: [{ name: 'Petrol', values: r.map((v) => v.petrol), colour: C.scenario, step: true }, { name: 'Diesel', values: r.map((v) => v.diesel), colour: C.india, step: true }] }); return { ...o, xAxis: { type: 'time', axisLabel: { color: C.ink3 } }, series: o.series.map((s: Option, i: number) => ({ ...s, data: r.map((v) => [v.date, i ? v.diesel : v.petrol]) })), tooltip: { ...o.tooltip, formatter: (p: Option[]) => tip(day(p[0].value[0]), p.map((q) => ({ name: q.seriesName, value: inr(q.value[1]), colour: q.color }))) } } }}
          table={() => ({ columns: ['Date', 'Petrol', 'Diesel'], rows: ref.revisions_2026.map((r) => [r.date, r.petrol, r.diesel]) })} read="Four increases in eleven days in May, after the Hormuz shock. Prices have not moved since." />
        <Figure title="Rupees per dollar" note="Daily, five years" height={280} deps={[d]} build={() => { const x = d.fx_history.date; const o = lines({ x, unit: '₹', hideLegend: true, series: [{ name: 'USD/INR', values: d.fx_history.value, colour: C.india }] }); return { ...o, xAxis: dates(x), series: [{ ...o.series[0], markLine: { symbol: 'none', silent: true, data: eventLines(x, [{ date: '2026-02-28', label: 'Hormuz disruption' }]) } }] } }} table={() => ({ columns: ['Date', 'USD/INR'], rows: d.fx_history.date.map((x, i) => [x, d.fx_history.value[i]]) })} read="A weaker rupee raises every imported barrel even if the dollar price stands still." />
      </div>
    </Section>

    <Section title="The national bill">
      <div className="grid gap-4 xl:grid-cols-2">
        <Panel title="What moves it" note={`${num(ref.imports.mbd)} mb/d of crude imports, ${pct(ref.imports.dependence_pct)} of consumption (${ref.imports.year})`}>
          <table className="table"><thead><tr><th>Change</th><th className="num">Effect on a year of imports</th></tr></thead><tbody>
            <tr><td className="strong">Crude up $1 a barrel</td><td className="num">+${num(d.bill_per_usd.usd_billion)} bn, ₹{num(d.bill_per_usd.inr_crore, 0)} crore</td></tr><tr><td className="strong">Rupee weaker by ₹1</td><td className="num">+₹{num(d.bill_per_inr * 1e5, 0)} crore</td></tr>
            <tr><td className="strong">Actual bill in {ref.imports.year}</td><td className="num">${num(ref.imports.bill_usd_bn, 1)} bn at an average {usd(history.at(-1)![1])}</td></tr><tr><td className="strong">At today&apos;s price for a full year</td><td className="num">${num(d.bill.usd_billion, 1)} bn</td></tr></tbody></table>
        </Panel>
        <Figure title="Who supplies the crude" note={`${ref.suppliers.period}, share of ${ref.suppliers.total_mbd} mb/d`} height={250} deps={[d]} build={() => { const other = ref.suppliers.total_mbd - ref.suppliers.items.reduce((a, s) => a + s.mbd, 0); const all = [...ref.suppliers.items, { country: 'Others', mbd: other }], tones = ['#5fd3c6', '#35b8a9', '#18a999', '#148679', '#11655c', C.muted]
          return { tooltip: { formatter: (p: Option) => tip(p.name, [{ name: 'Supplies', value: `${num(p.value, 2)} mb/d` }, { name: 'Share', value: pct(p.percent, 0) }]) }, series: [{ id: 'donut', type: 'pie', radius: ['52%', '80%'], center: ['50%', '50%'], itemStyle: { borderColor: C.surface, borderWidth: 2 }, label: { color: C.ink, fontSize: 12.5, formatter: '{b} {d}%' }, labelLine: { lineStyle: { color: C.lineStrong } }, data: all.map((s, i) => ({ name: s.country, value: s.mbd, itemStyle: { color: tones[i] } })) }] } }}
          table={() => ({ columns: ['Country', 'mb/d'], rows: ref.suppliers.items.map((s) => [s.country, s.mbd]) })} />
      </div>
    </Section>
    <Panel className="mt-10" title="Sources and assumptions">
      <ul className="grid gap-2 text-[13.5px] md:grid-cols-2 md:gap-x-10"><li><b className="font-medium text-ink">Pump price and taxes:</b> {ref.pump.source}. {ref.pump.note}</li><li><b className="font-medium text-ink">Refining, freight and margin:</b> {inr(d.processing.petrol)} for petrol and {inr(d.processing.diesel)} for diesel, the remainder of the {ref.calibration_year.label} average price ({ref.calibration_year.source}).</li><li><b className="font-medium text-ink">Indian basket:</b> Brent plus {usd(d.base.spread).replace('$-', '−$')}, the difference on {day(ref.basket.date)} ({ref.basket.source}).</li><li><b className="font-medium text-ink">Imports and suppliers:</b> {ref.imports.source}; {ref.suppliers.source}.</li><li><b className="font-medium text-ink">History:</b> {ref.history.source}</li><li><b className="font-medium text-ink">Reference data collected:</b> {day(ref.retrieved)}. It does not update by itself.</li></ul>
    </Panel>
  </>)
}

export default function India() {
  const d = useApi<IndiaData>('india')
  return <Page title="India impact" intro="Where petrol and diesel prices could go, how a barrel in dollars becomes a litre in rupees, and who gets what along the way."><Load from={d} height={520}>{(v) => <Body d={v} />}</Load></Page>
}
