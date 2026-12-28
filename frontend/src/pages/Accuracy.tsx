import { useState } from 'react'
import { Figure } from '../charts/Figure'
import { bars } from '../charts/options'
import { Go, Load, Page, Panel, Section, Segmented, StatRow } from '../components/ui'
import { useApi } from '../lib/api'
import { day, num, pct, signed, usd } from '../lib/format'
import { MODELS } from '../lib/models'
import { C } from '../lib/palette'
import type { AccuracyReport, LongLab, NlpLab, PointMetrics, ShortLab } from '../lib/types'
import { HORIZONS } from './Forecast'

type H = '1' | '7' | '15' | '30'
type Row = { key: string; model: string; m: PointMetrics }
const days = (h: H) => (h === '1' ? '1 day' : `${h} days`)
const KIND: Record<string, string> = { ensemble: 'Final blend', random_walk: 'Benchmark', v3_lstm: 'Previous version', v3_hybrid: 'Previous version' }
const kind = (key: string) => KIND[key] ?? MODELS.find((m) => m.key === key)?.family ?? ''
const colour = (key: string) => (key === 'ensemble' ? C.scenario : key === 'random_walk' ? C.ink2 : key.startsWith('v3') ? C.legacy : C.forecast)

function PriceModels({ a, s }: { a: AccuracyReport; s: ShortLab }) {
  const [h, setH] = useState<H>('7')
  const [period, setPeriod] = useState<'all' | 'test'>('all')
  const rows: Row[] = (period === 'all' ? a.models.map((m) => ({ key: m.key, model: m.model, m: m.scores[h] })) : Object.keys(s.metrics).map((key) => ({ key, model: s.names[key], m: s.metrics[key][h] })))
    .sort((x, y) => x.m.mape - y.m.mape)
  const calls = [...rows.filter((r) => r.m.direction !== null && r.key !== 'random_walk').map((r) => ({ key: r.key, model: r.model, value: r.m.direction })), { key: 'random_walk', model: 'Coin toss', value: 50 }].sort((x, y) => y.value - x.value)
  const up = period === 'all' ? a.always_up[h] : null, height = 90 + rows.length * 25, count = num(rows[0].m.n, 0), best = rows[0], still = rows.find((r) => r.key === 'random_walk')!
  return (
    <Section title="Price models, next 30 trading days" intro={period === 'all' ? `All ${rows.length} on the same ${num(a.days, 0)} days, ${a.period[0].slice(0, 4)} to ${a.period[1].slice(0, 4)}. Each day was forecast by a model trained only on earlier years. These years were also used to choose the models, so the final test is the stricter score.` : `The models kept for the final test, on ${s.protocol.n_test} days from ${day(s.protocol.test_start)} that no choice was based on.`}
      actions={<><Segmented label="Models" value={period} onChange={setPeriod} options={[{ value: 'all', label: 'All models' }, { value: 'test', label: 'Final test' }]} /><Segmented label="Days ahead" value={h} onChange={setH} options={HORIZONS} /></>}>
      <div className="grid gap-4 xl:grid-cols-2">
        <Figure title="Average error" note={`${days(h)} ahead, percent of the price. Shorter is better`} height={height} deps={[a, s, h, period]} replace
          build={() => bars({ x: rows.map((r) => r.model), unit: '%', digits: 2, horizontal: true, labels: true, min: 0, series: [{ name: 'Average error', values: rows.map((r) => r.m.mape), colours: rows.map((r) => colour(r.key)) }] })}
          table={() => ({ columns: ['Model', 'Average error %', 'Forecasts scored'], rows: rows.map((r) => [r.model, r.m.mape, r.m.n]) })}
          read={`${best.model} has the smallest average error, ${pct(best.m.mape, 2)}. Assuming the price does not change gives ${pct(still.m.mape, 2)}, so that is the number to beat. Errors are small one day ahead for every model because oil rarely moves far in a day.`} />
        <Figure title="Direction called correctly" note={`${days(h)} ahead, share of rises and falls. Longer is better`} height={height} deps={[a, s, h, period]} replace
          build={() => bars({ x: calls.map((r) => r.model), unit: '%', digits: 1, horizontal: true, labels: true, min: 0, max: 80, series: [{ name: 'Direction right', values: calls.map((r) => r.value), colours: calls.map((r) => colour(r.key)) }] })}
          table={() => ({ columns: ['Model', 'Direction right %'], rows: calls.map((r) => [r.model, r.value]) })}
          read={up === null ? 'The final blend did best at 30 days, on only 27 separate 30-day periods. "No change" makes no call, so it is not listed.' : `Prices rose in ${pct(up)} of these windows, so always saying "up" would score that much. "No change" makes no call, so it is not listed.`} />
      </div>
      <Panel className="mt-4" title={`Every score, ${days(h)} ahead`} note={`${count} forecasts for each model`}>
        <div className="overflow-x-auto"><table className="table"><thead><tr><th>Model</th><th>Type</th><th className="num">Average error</th><th className="num">MAE</th><th className="num">RMSE</th><th className="num">Direction right</th><th className="num">Against no change</th><th className="num">Weight in the forecast</th></tr></thead>
          <tbody>{rows.map((r) => <tr key={r.key}><td className="strong whitespace-nowrap"><span className="mr-2.5 inline-block h-2 w-2 rounded-full" style={{ background: colour(r.key) }} />{r.key === 'random_walk' ? 'No change (random walk)' : r.model}</td><td>{kind(r.key)}</td><td className="num strong">{pct(r.m.mape, 2)}</td><td className="num">{usd(r.m.mae)}</td><td className="num">{usd(r.m.rmse)}</td><td className="num">{r.key === 'random_walk' || r.m.direction === null ? 'no call' : pct(r.m.direction)}</td><td className="num">{r.key === 'random_walk' ? 'the benchmark' : signed(r.m.skill_rmse, 2)}</td><td className="num">{s.weights[r.key] ? pct(s.weights[r.key] * 100) : ''}</td></tr>)}</tbody></table></div>
      </Panel>
    </Section>
  )
}

function RangeModels({ s }: { s: ShortLab }) {
  const rows = [...s.density_leaderboard].sort((x, y) => x.score - y.score)
  return (
    <Panel title="Range models" note="How often outcomes stayed inside the stated range, validation years">
      <div className="overflow-x-auto"><table className="table"><thead><tr><th>Model</th><th className="num">Inside 80%</th><th className="num">Inside 95%</th><th className="num">Loss</th></tr></thead>
        <tbody>{rows.map((r, i) => <tr key={r.key}><td className="strong">{r.model}{i === 0 && <span className="ml-2 text-[12.5px] font-normal text-blue-ink">in use</span>}</td><td className="num">{pct(r.coverage80)}</td><td className="num">{pct(r.coverage95)}</td><td className="num">{num(r.score, 3)}</td></tr>)}</tbody></table></div>
      <p className="mt-3 text-[13.5px]">Closer to 80 and 95 is better. Loss also rewards narrow ranges: below 1.000 beats a fixed width. On the final test the model in use held {pct(s.intervals.v4_80.mean_coverage)} and {pct(s.intervals.v4_95.mean_coverage)}.</p>
    </Panel>
  )
}

function NewsModels({ n }: { n: NlpLab }) {
  const rows = ([['v4', 'FinBERT + impact head, in use'], ['finbert', 'FinBERT tone alone'], ['v3', 'Previous version'], ['majority', 'Always the commonest answer']] as const).map(([k, label]) => ({ k, label, r: n.independent[k] }))
  return (
    <Panel title="News models" note={`Bullish, neutral or bearish for oil, ${n.independent.v4.n} headlines labelled by other people`}>
      <div className="overflow-x-auto"><table className="table"><thead><tr><th>Model</th><th className="num">Accuracy</th><th className="num">Macro F1</th></tr></thead><tbody>{rows.map(({ k, label, r }) => <tr key={k}><td className="strong">{label}</td><td className="num strong">{pct(r.accuracy)}</td><td className="num">{pct(r.macro_f1)}</td></tr>)}</tbody></table></div>
      <p className="mt-3 text-[13.5px]">With {n.independent.v4.n} headlines, the true accuracy of the model in use lies between {pct(n.independent.v4.accuracy_ci[0], 0)} and {pct(n.independent.v4.accuracy_ci[1], 0)}.</p>
    </Panel>
  )
}

function LongModels({ l }: { l: LongLab }) {
  const months = ['1', '3', '6', '12', '24', '36'], models = [['v4', 'Extra Trees, in use'], ['v3', 'Previous version'], ['random_walk', 'No change']] as const
  return (
    <Panel title="3-year models" note={`Average error by months ahead, forecasts made in real time since ${l.series['3'].date[0].slice(0, 4)}`} className="mt-4">
      <div className="overflow-x-auto"><table className="table"><thead><tr><th>Model</th>{months.map((m) => <th key={m} className="num">{m} {m === '1' ? 'month' : 'months'}</th>)}</tr></thead>
        <tbody>{models.map(([k, label]) => <tr key={k}><td className="strong">{label}</td>{months.map((m) => <td key={m} className="num">{pct(l.metrics[m][k].mape)}</td>)}</tr>)}
          <tr><td className="strong">Direction right, Extra Trees</td>{months.map((m) => <td key={m} className="num">{pct(l.metrics[m].v4.direction)}</td>)}</tr>
          <tr><td className="strong">Inside the 80% range</td>{months.map((m) => <td key={m} className="num">{pct(l.coverage[m]['80'].coverage)}</td>)}</tr></tbody></table></div>
    </Panel>
  )
}

function Body({ a, s, l, n }: { a: AccuracyReport; s: ShortLab; l: LongLab; n: NlpLab }) {
  const m = s.metrics.ensemble, rw = s.metrics.random_walk
  return (<>
    <StatRow items={[
      { label: 'Average error, 1 day', value: pct(m['1'].mape), note: `no change: ${pct(rw['1'].mape)}`, colour: C.scenario }, { label: 'Average error, 30 days', value: pct(m['30'].mape), note: `no change: ${pct(rw['30'].mape)}`, colour: C.scenario },
      { label: 'Direction right, 30 days', value: pct(m['30'].direction), note: `always "down": ${pct(100 - s.direction_test.always_up)}`, colour: C.scenario }, { label: 'Inside the 95% range', value: pct(s.intervals.v4_95.mean_coverage), note: 'target: 95%', colour: C.forecast },
      { label: 'Headlines read correctly', value: pct(n.independent.v4.accuracy), note: `guessing: ${pct(n.independent.majority.accuracy)}`, colour: C.india } ]} />
    <p className="mt-3 text-[13.5px]">Scores of the models in use on the final test. Price forecasts are numbers, not yes or no answers, so they are judged by average error rather than a percentage of correct ones.</p>
    <PriceModels a={a} s={s} />
    <Section title="Range, news and long-term models"><div className="grid items-start gap-4 xl:grid-cols-2"><RangeModels s={s} /><NewsModels n={n} /></div><LongModels l={l} /><p className="mt-4"><Go to="/lab">Charts, tests and explanations in the Model Lab</Go></p></Section>
  </>)
}

export default function Accuracy() {
  const a = useApi<AccuracyReport>('lab/accuracy'), s = useApi<ShortLab>('lab/short'), l = useApi<LongLab>('lab/long'), n = useApi<NlpLab>('lab/nlp')
  return <Page title="Model accuracy" intro="Every model that was tried, scored on days and headlines it had never seen."><Load from={a}>{(x) => <Load from={s}>{(y) => <Load from={l}>{(z) => <Load from={n}>{(w) => <Body a={x} s={y} l={z} n={w} />}</Load>}</Load>}</Load>}</Load></Page>
}
