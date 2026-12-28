import { useEffect, useMemo, useRef, useState } from 'react'
import { Figure } from '../charts/Figure'
import { bars, fan, heat, type Option } from '../charts/options'
import { Icon } from '../components/Icons'
import { Change, Counter, cx, Load, Page, Panel, RiskTag, Section, Slider } from '../components/ui'
import { post, useApi, usePlatform } from '../lib/api'
import { inr, num, pct, signed, usd } from '../lib/format'
import { C } from '../lib/palette'
import type { Control, Outcome, ScenarioConfig, ScenarioResult, ScenarioValues } from '../lib/types'

const show = (c: Control) => (v: number) => (c.unit === 'Rs/$' ? inr(v) : c.unit === 'x' ? `${v.toFixed(2)}x` : c.unit === '%' ? signed(v, 2) : c.unit === '' ? v.toFixed(2) : c.unit === 'days' ? `${v} days` : c.key === 'disruption' ? `${num(v, 2)} ${c.unit}` : signed(v, 2, ` ${c.unit}`))

/** Keeps the latest answer on screen while the next one is computed. */
export function useScenario(values: ScenarioValues | null) {
  const { version } = usePlatform()
  const [result, setResult] = useState<ScenarioResult | null>(null)
  const [error, setError] = useState('')
  const key = JSON.stringify(values)
  useEffect(() => {
    if (!values) return
    const stop = new AbortController()
    const t = setTimeout(() => { post<ScenarioResult>('scenario', values, stop.signal).then((r) => { setResult(r); setError('') }).catch((e: Error) => { if (e.name !== 'AbortError') setError(e.message) }) }, 90)
    return () => { clearTimeout(t); stop.abort() }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key, version])
  return { result, error }
}

export function scenarioFan(r: ScenarioResult): Option {
  const o = fan({ history: r.history, dates: r.dates, median: r.median, path: r.projected, predictedColour: C.india, pathName: 'Scenario path (simulated)', lo80: r.lower, hi80: r.upper, colour: C.scenario, medianName: 'Scenario median', lines: [{ name: 'Baseline path (simulated)', values: r.baseline_projected, colour: C.forecast, width: 2.2 }] })
  return o
}

const OUT: { key: keyof Outcome; label: string; format: (v: number) => string }[] = [
  { key: 'wti', label: 'WTI crude', format: usd }, { key: 'petrol', label: 'Petrol, market-linked', format: inr }, { key: 'diesel', label: 'Diesel, market-linked', format: inr }, { key: 'import_bill', label: 'Crude import bill, a year', format: (v) => `$${num(v, 0)} bn` },
]

export function Outcomes({ r }: { r: ScenarioResult }) {
  return (
    <dl className="grid grid-cols-2 gap-px overflow-hidden rounded-[10px] border border-line bg-line xl:grid-cols-4">
      {OUT.map((o) => <div key={o.key} className="bg-panel px-5 py-4"><dt className="text-[13px] text-ink-3">{o.label}</dt><dd className="mt-1 text-[24px] font-semibold leading-tight tracking-[-0.02em] text-ink"><Counter value={r.simulated[o.key]} format={o.format} /></dd><dd className="mt-1 flex flex-wrap items-center gap-x-2 text-[13px] text-ink-3"><Change value={r.change_pct[o.key]} digits={1} />from {o.format(r.baseline[o.key])}</dd></div>)}
    </dl>
  )
}

function Body({ config }: { config: ScenarioConfig }) {
  const [values, setValues] = useState<ScenarioValues>(config.default)
  const [preset, setPreset] = useState('')
  const [expert, setExpert] = useState(false)
  const { result: r, error } = useScenario(values)
  const touched = useRef(false)
  // Live prices may change under an untouched page; follow them until the reader moves a control.
  useEffect(() => { if (!touched.current) setValues(config.default) }, [config.default])
  const pick = (key: string) => { const p = config.presets.find((x) => x.key === key)!; touched.current = true; setPreset(key); setValues({ ...config.default, ...p.values }) }
  const set = (key: string) => (v: number) => { touched.current = true; setPreset(''); setValues((s) => ({ ...s, [key]: v })) }
  const active = config.presets.find((p) => p.key === preset)
  const compare = useMemo(() => [...config.comparison].sort((a, b) => b.change_pct.wti - a.change_pct.wti), [config])
  const mark = r && { x: r.heatmap.supply.reduce((b, v, i) => (Math.abs(v - values.supply) < Math.abs(r.heatmap.supply[b] - values.supply) ? i : b), 0), y: r.heatmap.demand.reduce((b, v, i) => (Math.abs(v - values.demand) < Math.abs(r.heatmap.demand[b] - values.demand) ? i : b), 0) }

  return (<>
    <div className="no-scrollbar -mx-4 flex gap-2 overflow-x-auto px-4 pb-1 sm:mx-0 sm:flex-wrap sm:px-0">
      {config.presets.map((p) => <button key={p.key} type="button" aria-pressed={preset === p.key} onClick={() => pick(p.key)} className={cx('btn !min-h-9 !px-3.5 shrink-0', preset === p.key && '!border-amber !bg-amber-soft')}>{p.title}</button>)}
      <button type="button" className="btn !min-h-9 !px-3.5 shrink-0" onClick={() => { touched.current = false; setPreset(''); setValues(config.default) }}><Icon name="reset" size={15} />Reset</button>
    </div>
    <p className="mt-2 min-h-6 text-[14px]" aria-live="polite">{active?.text ?? 'Pick a story above or move the controls.'}</p>
    {error && <p role="alert" className="mt-2 text-down">{error}</p>}
    <div className="mt-4 grid gap-4 xl:grid-cols-[330px_minmax(0,1fr)]">
      <div className="grid content-start gap-4 md:grid-cols-2 xl:grid-cols-1">
        <Panel title="What changes"><div className="grid gap-4">{config.controls.map((c) => <Slider key={c.key} label={c.label} value={values[c.key]} min={c.min} max={c.max} step={c.step} onChange={set(c.key)} format={show(c)} help={c.help} colour={Math.abs(values[c.key] - config.default[c.key]) > c.step / 2 ? C.scenario : C.neutral} />)}</div></Panel>
        <Panel title="Assumptions" note="Economic judgement, not learned from data" actions={<button className="icon-btn" aria-expanded={expert} aria-label="Show assumptions" onClick={() => setExpert(!expert)}><Icon name="down" style={{ transform: expert ? 'rotate(180deg)' : undefined }} /></button>}>
          {expert ? <div className="grid gap-4">{config.assumptions.map((c) => <Slider key={c.key} label={c.label} value={values[c.key]} min={c.min} max={c.max} step={c.step} onChange={set(c.key)} format={show(c)} help={c.help} colour={C.neutral} />)}</div>
            : <ul className="grid gap-1 text-[13.5px]">{config.assumptions.map((c) => <li key={c.key} className="flex justify-between"><span>{c.label}</span><span className="tnum text-ink">{show(c)(values[c.key])}</span></li>)}</ul>}
        </Panel>
      </div>
      <div className="grid min-w-0 content-start gap-4">
        {r ? <>
          <Outcomes r={r} />
          <Figure title="WTI under this scenario" note="Blue is the trained forecast, amber the scenario with its 80% range" height={400} deps={[r]} build={() => scenarioFan(r)} actions={<span className="text-[13.5px]">Price risk <RiskTag level={r.risk_level} /></span>}
            table={() => ({ columns: ['Date', 'Baseline path (simulated)', 'Scenario path (simulated)', 'Baseline median', 'Scenario median', '80% low', '80% high'], rows: r.dates.map((d, i) => [d, r.baseline_projected[i], r.projected[i], r.baseline_path[i], r.median[i], r.lower[i], r.upper[i]]) })}
            read={<>Both lines follow the same simulated daily moves, so the gap between them is the effect of the scenario. Supply changes by <b className="font-medium text-ink">{signed(r.effect.supply_pct, 2)}</b> and demand by <b className="font-medium text-ink">{signed(r.effect.demand_pct, 2)}</b> of the world market. With an elasticity of {num(values.elasticity)}, that moves the price by {signed((Math.exp(r.effect.log_move) - 1) * 100)} once fully priced in, about two thirds of it within {values.speed} trading days.{r.effect.capped && ' The effect is capped because the formula stops being reliable for shocks this large.'}</>} />
          <div className="grid gap-4 lg:grid-cols-2">
            <Figure title="What drives the change" note="Contribution to the full price move, percentage points" height={290} deps={[r]} build={() => { const e = Object.entries(r.effect.contributions); return bars({ x: e.map((v) => v[0]), series: [{ name: 'Contribution', values: e.map((v) => v[1] * 100) }], unit: '%', diverging: true, horizontal: true, labels: true }) }}
              table={() => ({ columns: ['Driver', 'Contribution'], rows: Object.entries(r.effect.contributions).map(([k, v]) => [k, v * 100]) })} read="Amber pushes the price up, blue pulls it down." />
            <Figure title="Change from the baseline" note="After 30 trading days" height={290} deps={[r]} build={() => bars({ x: ['WTI', 'Petrol', 'Diesel', 'Import bill, $', 'Import bill, ₹'], series: [{ name: 'Change', values: [r.change_pct.wti, r.change_pct.petrol, r.change_pct.diesel, r.change_pct.import_bill, r.change_pct.import_bill_inr] }], unit: '%', diverging: true, horizontal: true, labels: true })}
              table={() => ({ columns: ['Measure', 'Baseline', 'Scenario', 'Change %'], rows: OUT.map((o) => [o.label, r.baseline[o.key], r.simulated[o.key], r.change_pct[o.key]]) })} read="Pump prices move less than crude because taxes and margins are fixed amounts." />
          </div>
        </> : <div className="skeleton h-[560px]" />}
      </div>
    </div>
    {r && <Section title="Compare and stress">
      <div className="grid gap-4 xl:grid-cols-2">
        <Figure title="WTI for every mix of supply and demand" note="Dollars after 30 trading days, other controls as set. Click a cell to use it" height={390} deps={[r, mark?.x, mark?.y]} build={() => { const all = r.heatmap.wti.flat(); return heat({ x: r.heatmap.supply.map((v) => signed(v, 2, '')), y: r.heatmap.demand.map((v) => signed(v, 0)), values: r.heatmap.wti, kind: 'sequential', min: Math.min(...all), max: Math.max(...all), format: (v) => num(v, 0), xName: 'Supply change, mb/d', yName: 'Demand change', mark: mark ?? undefined, tipTitle: (x, y) => `Supply ${signed(r.heatmap.supply[x], 2, ' mb/d')}, demand ${signed(r.heatmap.demand[y], 0)}` }) }}
          onClick={(p) => { touched.current = true; setPreset(''); setValues((s) => ({ ...s, supply: r.heatmap.supply[p.value[0]], demand: r.heatmap.demand[p.value[1]] })) }} table={() => ({ columns: ['Demand \\ supply', ...r.heatmap.supply.map(String)], rows: r.heatmap.demand.map((d, i) => [d, ...r.heatmap.wti[i]]) })} read="Brighter is more expensive. The outlined cell is closest to your settings. Prices climb fastest toward the corner where supply falls and demand rises." />
        <Figure title="The seven presets side by side" note="Change in WTI after 30 trading days. Click one to load it" height={390} deps={[compare]} build={() => bars({ x: compare.map((c) => c.title), series: [{ name: 'WTI', values: compare.map((c) => c.change_pct.wti) }], unit: '%', horizontal: true, diverging: true, labels: true, foot: (i) => `Petrol ${signed(compare[i].change_pct.petrol)}, import bill ${signed(compare[i].change_pct.import_bill_inr)} in rupees. Price risk: ${compare[i].risk_level.toLowerCase()}` })} onClick={(p) => { const c = compare.find((x) => x.title === p.name); if (c) { pick(c.key); window.scrollTo({ top: 0, behavior: 'smooth' }) } }}
          table={() => ({ columns: ['Preset', 'WTI', 'WTI %', 'Petrol %', 'Import bill in rupees %', 'Price risk'], rows: compare.map((c) => [c.title, c.simulated.wti, c.change_pct.wti, c.change_pct.petrol, c.change_pct.import_bill_inr, c.risk_level]) })} read="A weaker rupee leaves the dollar price alone and still raises Indian costs." />
      </div>
      <Panel className="mt-4" title="What is modelled and what is assumed">
        <div className="grid gap-x-10 gap-y-3 md:grid-cols-2"><p><b className="font-medium text-ink">From the trained models:</b> the baseline path and the width of the range, which the volatility model sets from the risk level.</p><p><b className="font-medium text-ink">Assumed:</b> how prices react to supply and demand. The formula is P₁/P₀ = [(1 + demand) / (1 + supply)]^(1/elasticity), with 0.24 taken from <a className="link" href="https://doi.org/10.1016/j.jmoneco.2018.08.004" target="_blank" rel="noreferrer">Caldara, Cavallo and Iacoviello (2019)</a>. World supply is {num(config.world_supply, 1)} mb/d. Halve the elasticity and every move roughly doubles.</p></div>
        <p className="mt-3">Price risk describes the width of the range: low below {pct(32, 0)} annual volatility, moderate to {pct(48, 0)}, elevated to {pct(70, 0)}, critical above. It is now {pct(r.implied_volatility, 0)}.</p>
      </Panel>
    </Section>}
  </>)
}

export default function Scenarios() {
  const c = useApi<ScenarioConfig>('scenario/config')
  return <Page title="Scenarios" intro="Ask what happens if a strait closes, OPEC+ cuts or the rupee slides, and see it against the trained forecast."><Load from={c} height={560}>{(d) => <Body config={d} />}</Load></Page>
}
