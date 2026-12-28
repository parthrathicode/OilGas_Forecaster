import { useState } from 'react'
import { Figure } from '../charts/Figure'
import { bars } from '../charts/options'
import { cx, Go, Load, Page, Panel, Section, Segmented, StatRow } from '../components/ui'
import { useApi } from '../lib/api'
import { day, num, pct, signed, usd } from '../lib/format'
import { MODELS } from '../lib/models'
import { C } from '../lib/palette'
import type { AccuracyReport, LongLab, NlpLab, PointMetrics, ShortLab } from '../lib/types'
import { HORIZONS } from './Forecast'

type H = '1' | '7' | '15' | '30'
type Row = { key: string; model: string; m: PointMetrics }
const days = (h: H) => (h === '1' ? '1 day' : `${h} days`)
const KIND: Record<string, string> = { ensemble: 'Final blend', random_walk: 'Benchmark', v3_lstm: 'Neural network', v3_hybrid: 'Neural network' }
const kind = (key: string) => KIND[key] ?? MODELS.find((m) => m.key === key)?.family ?? ''
const colour = (key: string) => (key === 'ensemble' ? C.scenario : key === 'random_walk' ? C.ink2 : key.startsWith('v3') ? C.legacy : C.forecast)

const HOW: Record<string, string> = {
  ensemble: 'The model in use. It blends the attention LSTM, the Transformer and ridge regression with the assumption of no change, using weights learned from past forecasts.',
  random_walk: 'Assumes tomorrow costs the same as today. It learns nothing, so every other model has to be compared with it.',
  v3_hybrid: 'A two-layer LSTM that reads the recent price together with a market-risk score taken from oil options, so its forecast can differ between calm and stressed markets. Used in the previous version.',
  v3_lstm: 'A two-layer LSTM blended with the outcomes of the most similar past price patterns. Used in the previous version.',
}
const how = (key: string) => HOW[key] ?? MODELS.find((m) => m.key === key)?.how ?? ''
/** 100% minus the average percentage miss. It says how close a price was, not how often a call was right. */
export const priceAccuracy = (m: PointMetrics) => 100 - m.mape
const title = (key: string, model: string) => (key === 'random_walk' ? 'No change (benchmark)' : key === 'ensemble' ? `${model} (in use)` : model)

function EveryModel({ a }: { a: AccuracyReport }) {
  const [key, setKey] = useState('v3_hybrid')
  const rows = [...a.models].sort((x, y) => x.scores['7'].mape - y.scores['7'].mape), pick = a.models.find((m) => m.key === key)!, still = a.models.find((m) => m.key === 'random_walk')!.scores
  const one = pick.scores['1'], week = pick.scores['7']
  const matrix: [string, (m: PointMetrics) => string][] = [['Price accuracy', (m) => pct(priceAccuracy(m), 2)], ['Average error (MAPE)', (m) => pct(m.mape, 2)], ['Average miss (MAE)', (m) => usd(m.mae)], ['RMSE', (m) => usd(m.rmse)], ['Symmetric error (sMAPE)', (m) => pct(m.smape, 2)], ['Forecasts scored', (m) => num(m.n, 0)]]
  return (
    <Section title="Every model and its accuracy" intro={`Price accuracy is 100% minus the average error: 98% means the forecast missed the real price by 2% on average. All ${rows.length} were scored on the same ${num(a.days, 0)} days, ${a.period[0].slice(0, 4)} to ${a.period[1].slice(0, 4)}, and learned only from earlier years. Pick a model to see its scores.`}>
      <div className="grid items-start gap-4 xl:grid-cols-[minmax(0,1.15fr)_minmax(0,1fr)]">
        <Panel title="Price accuracy" note="Higher is better">
          <table className="table"><thead><tr><th>Model</th><th className="hidden sm:table-cell">Type</th><th className="num">1 day ahead</th><th className="num !pr-2">7 days ahead</th></tr></thead>
            <tbody>{rows.map((r) => <tr key={r.key} className={cx(r.key === key && 'bg-hover')}><td className="strong !pl-2"><button type="button" aria-pressed={r.key === key} onClick={() => setKey(r.key)} className="flex w-full items-center text-left hover:underline"><span className="mr-2.5 h-2 w-2 shrink-0 rounded-full" style={{ background: colour(r.key) }} />{title(r.key, r.model)}</button></td><td className="hidden sm:table-cell">{kind(r.key)}</td><td className="num strong">{pct(priceAccuracy(r.scores['1']))}</td><td className="num strong !pr-2">{pct(priceAccuracy(r.scores['7']))}</td></tr>)}</tbody></table>
        </Panel>
        <div className="grid gap-4 xl:sticky xl:top-[76px]">
          <Panel title={title(key, pick.model)} note={kind(key)}>
            <div aria-live="polite"><p className="text-[14.5px]">{how(key)}</p>
              <dl className="mt-5 grid grid-cols-2 gap-4">{([['1 day ahead', one], ['7 days ahead', week]] as const).map(([label, m]) => <div key={label}><dt className="text-[13px] text-ink-3">Price accuracy, {label}</dt><dd className="tnum mt-0.5 text-[40px] font-semibold leading-none tracking-[-0.035em] text-ink">{pct(priceAccuracy(m))}</dd></div>)}</dl>
              <table className="table mt-5"><thead><tr><th>Metric</th><th className="num">1 day</th><th className="num !pr-0">7 days</th></tr></thead><tbody>{matrix.map(([label, f]) => <tr key={label}><td>{label}</td><td className="num strong">{f(one)}</td><td className="num strong !pr-0">{f(week)}</td></tr>)}</tbody></table></div>
          </Panel>
          <Panel title="How to read these numbers"><p className="text-[14px]">Assuming no change also scores {pct(priceAccuracy(still['1']))} and {pct(priceAccuracy(still['7']))}, because oil seldom moves far in a week. So these figures show how close the forecasts are, not that a model beats the market. At 30 days price accuracy is about {pct(priceAccuracy(a.models.find((m) => m.key === 'ensemble')!.scores['30']), 0)}. Direction, longer horizons and news are scored separately below.</p></Panel>
        </div>
      </div>
    </Section>
  )
}

function PriceModels({ a, s }: { a: AccuracyReport; s: ShortLab }) {
  const [h, setH] = useState<H>('7')
  const [period, setPeriod] = useState<'all' | 'test'>('all')
  const rows: Row[] = (period === 'all' ? a.models.map((m) => ({ key: m.key, model: m.model, m: m.scores[h] })) : Object.keys(s.metrics).map((key) => ({ key, model: s.names[key], m: s.metrics[key][h] })))
    .sort((x, y) => x.m.mape - y.m.mape)
  const calls = [...rows.filter((r) => r.m.direction !== null && r.key !== 'random_walk').map((r) => ({ key: r.key, model: r.model, value: r.m.direction })), { key: 'random_walk', model: 'Coin toss', value: 50 }].sort((x, y) => y.value - x.value)
  const up = period === 'all' ? a.always_up[h] : null, height = 90 + rows.length * 25, count = num(rows[0].m.n, 0), best = rows[0], still = rows.find((r) => r.key === 'random_walk')!
  return (
    <Section title="Average error and direction, 1 to 30 days" intro={period === 'all' ? `All ${rows.length} on the same ${num(a.days, 0)} days, ${a.period[0].slice(0, 4)} to ${a.period[1].slice(0, 4)}. Each day was forecast by a model trained only on earlier years. These years were also used to choose the models, so the final test is the stricter score.` : `The models kept for the final test, on ${s.protocol.n_test} days from ${day(s.protocol.test_start)} that no choice was based on.`}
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
      <Go to="/lab?tab=news" className="mt-2">Confusion matrix and mistakes</Go>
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
      { label: 'Price accuracy, 1 day ahead', value: pct(priceAccuracy(m['1'])), note: `no change: ${pct(priceAccuracy(rw['1']))}`, colour: C.scenario }, { label: 'Price accuracy, 7 days ahead', value: pct(priceAccuracy(m['7'])), note: `no change: ${pct(priceAccuracy(rw['7']))}`, colour: C.scenario },
      { label: 'Prices inside the 95% range', value: pct(s.intervals.v4_95.mean_coverage), note: 'target: 95%', colour: C.forecast } ]} />
    <p className="mt-3 text-[13.5px]">The model in use on the final test: {s.protocol.n_test} days from {day(s.protocol.test_start)} that no choice was based on.</p>
    <EveryModel a={a} />
    <PriceModels a={a} s={s} />
    <Section title="Range, news and long-term models"><div className="grid items-start gap-4 xl:grid-cols-2"><RangeModels s={s} /><NewsModels n={n} /></div><LongModels l={l} /><p className="mt-4"><Go to="/lab">Charts, tests and explanations in the Model Lab</Go></p></Section>
  </>)
}

export default function Accuracy() {
  const a = useApi<AccuracyReport>('lab/accuracy'), s = useApi<ShortLab>('lab/short'), l = useApi<LongLab>('lab/long'), n = useApi<NlpLab>('lab/nlp')
  return <Page title="Model accuracy" intro="Every model, what it does and how it scored on days and headlines it had never seen."><Load from={a}>{(x) => <Load from={s}>{(y) => <Load from={l}>{(z) => <Load from={n}>{(w) => <Body a={x} s={y} l={z} n={w} />}</Load>}</Load>}</Load>}</Load></Page>
}
