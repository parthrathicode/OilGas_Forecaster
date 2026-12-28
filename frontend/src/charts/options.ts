import { day, num } from '../lib/format'
import { C, DIVERGING, pick, ROLE, SEQUENTIAL, SERIES } from '../lib/palette'
import type { Candles, ChartEvent } from '../lib/types'

export type Option = Record<string, any>
export type Table = { columns: string[]; rows: (string | number | null | undefined)[][] }
type Values = (number | null)[]

export const escape = (s: unknown) => String(s ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' })[c]!)
export interface TipRow { name: string; value: string; colour?: string }
export const tip = (title: string, rows: TipRow[], foot = '') =>
  `<div style="font-size:12.5px;color:${C.ink3};margin-bottom:${rows.length ? 5 : 0}px">${escape(title)}</div>` +
  rows.map((r) => `<div style="display:flex;justify-content:space-between;gap:18px;line-height:1.65"><span style="color:${C.ink2}">${r.colour ? `<i style="display:inline-block;width:10px;height:3px;border-radius:2px;margin-right:7px;vertical-align:middle;background:${r.colour}"></i>` : ''}${escape(r.name)}</span><b style="font-weight:550;font-variant-numeric:tabular-nums">${escape(r.value)}</b></div>`).join('') +
  (foot && `<div style="font-size:12px;color:${C.ink3};margin-top:5px;line-height:1.45">${escape(foot)}</div>`)

export const withUnit = (v: number | null | undefined, unit = '', digits = 2) => {
  if (v === null || v === undefined) return 'n/a'
  if (unit.startsWith('$')) return `$${num(v, digits)}${unit.slice(1)}`
  if (unit === '₹') return `₹${num(v, digits)}`
  return `${num(v, digits)}${unit === '%' ? '%' : unit ? ` ${unit}` : ''}`
}

export const crosshair = { type: 'cross', lineStyle: { color: C.muted, type: 'solid', width: 1 }, crossStyle: { color: C.muted, type: 'solid', width: 1 }, label: { backgroundColor: C.raised, borderColor: C.lineStrong, borderWidth: 1, color: C.ink, fontSize: 11.5 } }
export const fit = (over: Option = {}) => ({ left: 4, right: 28, top: 36, bottom: 6, outerBoundsMode: 'same', outerBoundsContain: 'axisLabel', ...over })
export const legend = (over: Option = {}) => ({ type: 'scroll', top: 0, left: 0, right: 0, itemWidth: 14, itemHeight: 3, itemGap: 18, icon: 'roundRect', ...over })
export const zoom = (over: Option = {}) => [{ type: 'inside', zoomOnMouseWheel: 'ctrl', moveOnMouseWheel: false, moveOnMouseMove: true, ...over }]
export const slider = (over: Option = {}) => ({ type: 'slider', height: 20, bottom: 4, borderColor: 'transparent', backgroundColor: C.raised, fillerColor: 'rgba(62,123,250,.16)', handleSize: 14, handleStyle: { color: C.ink2, borderColor: C.ink2 }, moveHandleSize: 0, showDetail: false, brushSelect: false, dataBackground: { lineStyle: { color: C.lineStrong }, areaStyle: { color: C.lineStrong, opacity: 0.35 } }, selectedDataBackground: { lineStyle: { color: C.neutral }, areaStyle: { color: C.neutral, opacity: 0.3 } }, ...over })
const dateLabel = (v: string) => { const d = new Date(v); return Number.isNaN(d.getTime()) ? v : d.toLocaleDateString('en-GB', { day: 'numeric', month: 'short' }) }
const longLabel = (v: string) => { const d = new Date(v.length === 7 ? `${v}-01` : v); return Number.isNaN(d.getTime()) ? v : d.toLocaleDateString('en-GB', { month: 'short', year: 'numeric' }) }
export const dates = (x: string[], over: Option = {}) => {
  const span = x.length > 1 ? (Date.parse(x.at(-1)!) - Date.parse(x[0])) / 864e5 : 0
  return { type: 'category', data: x, boundaryGap: false, axisLabel: { formatter: span > 330 ? longLabel : dateLabel, interval: 'auto', showMinLabel: false, showMaxLabel: false }, axisPointer: { label: { formatter: (p: Option) => day(p.value) } }, ...over }
}
export const values = (unit = '', over: Option = {}) => ({ type: 'value', scale: true, splitNumber: 5, axisLabel: { formatter: (v: number) => (unit.startsWith('$') ? `$${v}` : unit === '%' ? `${v}%` : unit === '₹' ? `₹${v}` : `${v}`) }, axisPointer: { label: { formatter: (p: Option) => withUnit(p.value, unit, 1) } }, ...over })

function nearest(x: string[], date: string) { const i = x.findIndex((d) => d >= date); return i < 0 ? null : i }
export const eventLines = (x: string[], events: ChartEvent[]) => events.flatMap((e) => {
  const i = nearest(x, e.date)
  return i === null || (i === 0 && x[0] > e.date) ? [] : [{ xAxis: i, label: { formatter: e.label, position: 'insideEndTop', color: C.ink3, fontSize: 11 }, lineStyle: { color: C.muted, type: [3, 4], width: 1 } }]
})

/* ------------------------------------------------------------------ fan */
/** Past predictions. Charts whose own colour is close to it pass another one. */
export const PREDICTED = C.india
export interface Fan {
  history: { date: string[]; price: number[]; predicted?: Values }; dates: string[]; median: number[]; path?: number[]; pathName?: string; predictedName?: string; predictedColour?: string; showMedian?: boolean; lo80: number[]; hi80: number[]; lo95?: number[]; hi95?: number[]
  unit?: string; colour?: string; medianName?: string; lines?: { name: string; values: Values; colour: string; dash?: boolean; width?: number; from?: number }[]; simulated?: number[][]; actual?: number[]; originLabel?: string; historyName?: string; log?: boolean; events?: ChartEvent[]
}
export function fan(f: Fan): Option {
  const n = f.history.date.length, x = [...f.history.date, ...f.dates], unit = f.unit ?? '$', colour = f.colour ?? C.forecast, spot = f.history.price[n - 1]
  const ahead = (v: Values, start: number | null = spot): Values => [...Array<null>(n - 1).fill(null), start, ...v]
  const band = (name: string, lo: number[], hi: number[], opacity: number): Option[] => [
    { id: `${name}-lo`, name: `${name} lower`, type: 'line', stack: name, stackStrategy: 'all', data: ahead(lo), symbol: 'none', lineStyle: { opacity: 0 }, silent: true, tooltip: { show: false } },
    { id: name, name, type: 'line', stack: name, stackStrategy: 'all', data: ahead(hi.map((h, i) => h - lo[i]), 0), symbol: 'none', lineStyle: { opacity: 0 }, itemStyle: { color: colour, opacity: opacity + 0.25 }, areaStyle: { color: colour, opacity }, silent: true },
  ]
  // The line drawn ahead is one typical route that ends on the median; the median itself stays in the tooltip and the table.
  const medianName = f.medianName ?? 'Forecast median', historyName = f.historyName ?? 'Observed', path = f.path ?? f.median, pathName = f.path ? f.pathName ?? 'Simulated path' : medianName
  const predicted = f.history.predicted?.some((v) => v !== null) ? f.history.predicted : undefined, predictedName = f.predictedName ?? 'Predicted a day earlier', predictedColour = f.predictedColour ?? PREDICTED
  const series: Option[] = [
    ...(f.lo95 && f.hi95 ? band('95% range', f.lo95, f.hi95, 0.13) : []), ...band('80% range', f.lo80, f.hi80, 0.24),
    ...(f.simulated ?? []).map((p, i) => ({ id: `sim${i}`, name: 'Simulated paths', type: 'line', data: ahead(p), symbol: 'none', silent: true, lineStyle: { color: pick('#9db9ef', '#5f86d8'), width: 0.9, opacity: 0.42 }, itemStyle: { color: pick('#9db9ef', '#5f86d8') }, z: 2 })),
    { id: 'history', name: historyName, type: 'line', data: [...f.history.price, ...Array<null>(f.dates.length).fill(null)], symbol: 'none', lineStyle: { color: C.observed, width: 1.8 }, itemStyle: { color: C.observed }, z: 4,
      markLine: { symbol: 'none', silent: true, animation: false, data: [{ xAxis: n - 1, label: { formatter: f.originLabel ?? 'Last price', position: 'end', color: C.ink2, fontSize: 12 }, lineStyle: { color: C.ink3, type: 'solid', width: 1 } }, ...eventLines(x, f.events ?? [])] } },
    ...(predicted ? [{ id: 'predicted', name: predictedName, type: 'line', data: [...predicted, ...Array<null>(f.dates.length).fill(null)], symbol: 'none', connectNulls: true, lineStyle: { color: predictedColour, width: 1.6 }, itemStyle: { color: predictedColour }, z: 5 }] : []),
    { id: 'path', name: pathName, type: 'line', data: ahead(path), symbol: 'none', lineJoin: 'round', lineStyle: { color: colour, width: 2.2 }, itemStyle: { color: colour }, z: 5 },
    ...(f.path && f.showMedian ? [{ id: 'median', name: medianName, type: 'line', data: ahead(f.median), symbol: 'none', lineStyle: { color: C.ink2, width: 1.4, type: [5, 4] }, itemStyle: { color: C.ink2 }, z: 5 }] : []),
    ...(f.lines ?? []).map((l) => ({ id: l.name, name: l.name, type: 'line', data: ahead(l.values, l.from ?? spot), symbol: 'none', lineStyle: { color: l.colour, width: l.width ?? 1.6, type: l.dash ? [5, 4] : 'solid' }, itemStyle: { color: l.colour }, z: 4 })),
    ...(f.actual ? [{ id: 'actual', name: 'What happened', type: 'line', data: ahead(f.actual), symbol: 'none', lineStyle: { color: C.observed, width: 1.8 }, itemStyle: { color: C.observed }, z: 6 }] : []),
  ]
  const names = [historyName, ...(predicted ? [predictedName] : []), pathName, ...(f.path && f.showMedian ? [medianName] : []), '80% range', ...(f.lo95 ? ['95% range'] : []), ...(f.lines ?? []).map((l) => l.name), ...(f.simulated?.length ? ['Simulated paths'] : [])]
  return {
    grid: fit({ top: 54 }), legend: legend({ data: names }), dataZoom: zoom(), xAxis: dates(x),
    yAxis: f.log ? { ...values(unit), type: 'log' } : values(unit), series,
    tooltip: { trigger: 'axis', axisPointer: crosshair, formatter: (p: Option[]) => {
      const i = p[0].dataIndex, k = i - n
      if (k < 0) return tip(day(x[i]), [{ name: historyName, value: withUnit(f.history.price[i], unit), colour: C.observed }, ...(predicted && predicted[i] !== null ? [{ name: predictedName, value: withUnit(predicted[i], unit), colour: predictedColour }] : [])])
      return tip(`${day(x[i])}, step ${k + 1}`, [...(f.actual ? [{ name: 'What happened', value: withUnit(f.actual[k], unit), colour: C.observed }] : []), ...(f.path ? [{ name: pathName, value: withUnit(path[k], unit), colour }] : []), { name: medianName, value: withUnit(f.median[k], unit), colour: f.path ? undefined : colour },
        { name: '80% range', value: `${withUnit(f.lo80[k], unit)} to ${withUnit(f.hi80[k], unit)}` }, ...(f.lo95 && f.hi95 ? [{ name: '95% range', value: `${withUnit(f.lo95[k], unit)} to ${withUnit(f.hi95[k], unit)}` }] : []),
        ...(f.lines ?? []).map((l) => ({ name: l.name, value: withUnit(l.values[k], unit), colour: l.colour }))])
    } },
  }
}

/* ---------------------------------------------------------------- lines */
export interface LineSpec { name: string; values: Values; colour?: string; width?: number; dash?: boolean; area?: boolean; step?: boolean }
export interface Lines { x: (string | number)[]; series: LineSpec[]; unit?: string; digits?: number; events?: ChartEvent[]; xName?: string; yName?: string; isDate?: boolean; range?: [number, number]; min?: number; max?: number; reference?: { value: number; label: string }; slider?: boolean; hideLegend?: boolean; shade?: { from: string; to: string; label: string }[]; start?: number }
export function lines(o: Lines): Option {
  const isDate = o.isDate ?? typeof o.x[0] === 'string', unit = o.unit ?? '', showLegend = !o.hideLegend && o.series.length > 1
  const marks = [...(o.reference ? [{ yAxis: o.reference.value, label: { formatter: o.reference.label, position: 'insideEndTop', color: C.ink2, fontSize: 11.5 }, lineStyle: { color: C.ink3, type: [4, 4], width: 1 } }] : []), ...(isDate ? eventLines(o.x as string[], o.events ?? []) : [])]
  return {
    grid: fit({ top: showLegend ? 40 : 18, bottom: (o.slider ? 34 : 6) + (o.xName ? 20 : 0) }), ...(showLegend && { legend: legend({ data: o.series.map((s) => s.name) }) }),
    dataZoom: [...zoom({ start: o.start ?? 0, end: 100 }), ...(o.slider ? [slider({ start: o.start ?? 0, end: 100 })] : [])],
    xAxis: { ...(isDate ? dates(o.x as string[]) : { type: 'category', data: o.x, boundaryGap: false }), ...(o.xName && { name: o.xName, nameLocation: 'middle', nameGap: 26 }) },
    yAxis: values(unit, { min: o.min, max: o.max, scale: o.min === undefined, name: o.yName }),
    tooltip: { trigger: 'axis', axisPointer: crosshair, formatter: (p: Option[]) => tip(isDate ? day(p[0].axisValue) : `${o.xName ?? ''} ${p[0].axisValue}`.trim(), o.series.map((s, i) => ({ name: s.name, value: withUnit(s.values[p[0].dataIndex], unit, o.digits ?? 2), colour: s.colour ?? SERIES[i] }))) },
    series: o.series.map((s, i) => ({
      id: s.name, name: s.name, type: 'line', data: s.values, symbol: o.x.length < 16 ? 'circle' : 'none', symbolSize: 6, step: s.step ? 'end' : undefined, connectNulls: false, sampling: o.x.length > 1500 ? 'lttb' : undefined,
      lineStyle: { color: s.colour ?? SERIES[i], width: s.width ?? 1.8, type: s.dash ? [5, 4] : 'solid' }, itemStyle: { color: s.colour ?? SERIES[i] }, ...(s.area && { areaStyle: { color: s.colour ?? SERIES[i], opacity: 0.14 } }),
      ...(i === 0 && marks.length > 0 && { markLine: { symbol: 'none', silent: true, animation: false, data: marks } }),
      ...(i === 0 && o.shade && { markArea: { silent: true, itemStyle: { color: 'rgba(125,143,163,.07)' }, label: { color: C.ink3, fontSize: 11.5, position: 'insideTop' }, data: o.shade.map((s2) => [{ name: s2.label, xAxis: nearest(o.x as string[], s2.from) ?? 0 }, { xAxis: nearest(o.x as string[], s2.to) ?? o.x.length - 1 }]) } }),
    })),
  }
}

/* ----------------------------------------------------------------- bars */
export interface Bars { x: (string | number)[]; series: { name: string; values: Values; colour?: string; colours?: string[] }[]; unit?: string; digits?: number; horizontal?: boolean; labels?: boolean; stack?: boolean; diverging?: boolean; reference?: { value: number; label: string }; min?: number; max?: number; xName?: string; yName?: string; histogram?: boolean; foot?: (i: number) => string }
export function bars(o: Bars): Option {
  const unit = o.unit ?? '', digits = o.digits ?? 1, many = o.series.length > 1
  const category = { type: 'category', data: o.x, inverse: o.horizontal, axisLabel: { interval: o.horizontal || (!o.histogram && o.x.length < 14) ? 0 : 'auto', width: o.horizontal ? 190 : undefined, overflow: o.horizontal ? 'truncate' : undefined, color: C.ink2 }, axisLine: { show: !o.horizontal && !o.diverging }, ...(o.xName && { name: o.xName, nameLocation: 'middle', nameGap: 26 }) }
  const value = values(unit, { scale: false, min: o.min, max: o.max, name: o.yName, ...(o.horizontal && { splitNumber: 4 }), ...(o.diverging && o.labels && o.min === undefined && { boundaryGap: ['14%', '14%'] }) })
  return {
    grid: fit({ top: many ? 40 : o.yName ? 30 : o.horizontal && o.reference ? 26 : 16, right: o.horizontal && o.labels ? 62 : 14, bottom: o.xName ? 26 : 6 }), ...(many && { legend: legend({ itemHeight: 9, itemWidth: 9 }) }),
    xAxis: o.horizontal ? value : category, yAxis: o.horizontal ? category : value,
    tooltip: { trigger: 'axis', axisPointer: { type: 'shadow', shadowStyle: { color: 'rgba(125,143,163,.09)' } }, formatter: (p: Option[]) => { const i = p[0].dataIndex; return tip(String(o.x[i]), o.series.map((s, k) => ({ name: s.name, value: withUnit(s.values[i], unit, digits), colour: s.colours?.[i] ?? s.colour ?? SERIES[k] })), o.foot?.(i)) } },
    series: o.series.map((s, k) => ({
      id: s.name, name: s.name, type: 'bar', stack: o.stack ? 'total' : undefined, barMaxWidth: o.histogram ? undefined : 26, barCategoryGap: o.histogram ? '6%' : '34%', barGap: '12%', itemStyle: { color: s.colour ?? SERIES[k], ...(o.stack && { borderColor: C.surface, borderWidth: 1 }) },
      data: s.values.map((v, i) => ({ value: v, itemStyle: { ...(s.colours && { color: s.colours[i] }), ...(o.diverging && !s.colours && { color: (v ?? 0) >= 0 ? C.scenario : C.forecast }), borderRadius: o.stack ? 0 : o.horizontal ? ((v ?? 0) < 0 ? [3, 0, 0, 3] : [0, 3, 3, 0]) : (v ?? 0) < 0 ? [0, 0, 3, 3] : [3, 3, 0, 0] }, ...(o.labels && { label: { position: o.horizontal ? ((v ?? 0) < 0 ? 'left' : 'right') : (v ?? 0) < 0 ? 'bottom' : 'top' } }) })),
      ...(o.labels && { label: { show: true, color: C.ink, fontSize: 12, formatter: (p: Option) => withUnit(p.value, unit, digits) } }), animationDelay: (i: number) => i * 28,
      ...(k === 0 && o.reference && { markLine: { symbol: 'none', silent: true, data: [{ [o.horizontal ? 'xAxis' : 'yAxis']: o.reference.value, label: { formatter: o.reference.label, position: o.horizontal ? 'start' : 'insideEndTop', color: C.ink2, fontSize: 11.5 }, lineStyle: { color: C.ink2, type: [4, 4], width: 1 } }] } }),
    })),
  }
}

/* -------------------------------------------------------------- heatmap */
export interface Heat { x: (string | number)[]; y: (string | number)[]; values: (number | null)[][]; kind: 'sequential' | 'diverging'; min: number; max: number; format: (v: number) => string; xName?: string; yName?: string; labels?: boolean; mark?: { x: number; y: number }; rotate?: number; tipTitle?: (x: number, y: number) => string; fontSize?: number }
export function heat(o: Heat): Option {
  const middle = (o.min + o.max) / 2, reach = (o.max - o.min) / 2
  return {
    grid: fit({ top: 8, right: 8, left: o.yName ? 24 : 4, bottom: o.xName ? 26 : 4 }),
    xAxis: { type: 'category', data: o.x, axisLabel: { interval: 0, rotate: o.rotate ?? 0, color: C.ink2, fontSize: 11.5, hideOverlap: false }, axisLine: { show: false }, ...(o.xName && { name: o.xName, nameLocation: 'middle', nameGap: 26 }) },
    yAxis: { type: 'category', data: o.y, axisLabel: { interval: 0, color: C.ink2, fontSize: 11.5 }, axisLine: { show: false }, ...(o.yName && { name: o.yName, nameLocation: 'middle', nameGap: 44 }) },
    visualMap: { show: false, min: o.min, max: o.max, inRange: { color: o.kind === 'sequential' ? SEQUENTIAL : DIVERGING } },
    tooltip: { formatter: (p: Option) => tip(o.tipTitle?.(p.value[0], p.value[1]) ?? `${o.y[p.value[1]]} and ${o.x[p.value[0]]}`, [{ name: 'Value', value: p.value[2] === null ? 'n/a' : o.format(p.value[2]) }]) },
    series: [{ id: 'heat', type: 'heatmap', animationDuration: 500, itemStyle: { borderColor: C.surface, borderWidth: 2, borderRadius: 3 }, emphasis: { itemStyle: { borderColor: C.ink } },
      data: o.values.flatMap((row, y) => row.map((v, x) => { const strong = v !== null && (o.kind === 'sequential' ? (v - o.min) / (o.max - o.min) > 0.72 : (v - middle) / reach > 0.8 || (v - middle) / reach < -0.8); return { value: [x, y, v], label: { color: strong ? pick('#0a0f16', '#ffffff') : C.ink }, ...(o.mark?.x === x && o.mark.y === y && { itemStyle: { borderColor: C.ink, borderWidth: 2 } }) } })),
      label: { show: o.labels ?? true, fontSize: o.fontSize ?? 11.5, formatter: (p: Option) => (p.value[2] === null ? '' : o.format(p.value[2])) } }],
  }
}

/* -------------------------------------------------------------- scatter */
export function scatter(o: { groups: { name: string; points: number[][]; colour: string; size?: number }[]; xName: string; yName: string; unit?: string; diagonal?: [number, number]; diagonalName?: string; tipFor?: (p: number[]) => TipRow[]; zeroLine?: boolean }): Option {
  return {
    grid: fit({ top: o.groups.length > 1 ? 40 : 24, bottom: 28, left: 26 }), ...(o.groups.length > 1 && { legend: legend({ icon: 'circle', itemWidth: 8, itemHeight: 8 }) }), dataZoom: [],
    xAxis: { ...values(o.unit), name: o.xName, nameLocation: 'middle', nameGap: 28, splitLine: { show: false } }, yAxis: { ...values(o.unit), name: o.yName, nameLocation: 'middle', nameGap: 44 },
    tooltip: { formatter: (p: Option) => (p.seriesType === 'line' ? '' : tip(p.seriesName, o.tipFor?.(p.value) ?? [{ name: o.xName, value: withUnit(p.value[0], o.unit) }, { name: o.yName, value: withUnit(p.value[1], o.unit) }])) },
    series: [...o.groups.map((g) => ({ id: g.name, name: g.name, type: 'scatter', data: g.points, symbolSize: g.size ?? 6, itemStyle: { color: g.colour, opacity: 0.55 }, emphasis: { itemStyle: { opacity: 1, borderColor: C.ink, borderWidth: 1 } }, large: false })),
      ...(o.diagonal ? [{ id: 'diagonal', name: o.diagonalName ?? 'Perfect match', type: 'line', data: [[o.diagonal[0], o.diagonal[0]], [o.diagonal[1], o.diagonal[1]]], symbol: 'none', silent: true, lineStyle: { color: C.ink3, width: 1.2, type: [4, 4] }, itemStyle: { color: C.ink3 } }] : [])],
  }
}

/* -------------------------------------------------------------- candles */
export function candles(d: Candles, show: { ma: boolean; bands: boolean; rsi: boolean; macd: boolean; events: boolean }, start: number): Option {
  const panes = ['volume', ...(show.rsi ? ['rsi'] : []), ...(show.macd ? ['macd'] : [])], unit = '$', x = d.date
  const lower = 70, gap = 18, bottom = 54
  const grids: Option[] = [{ left: 50, right: 12, top: 38, bottom: bottom + panes.length * (lower + gap) }, ...panes.map((_, i) => ({ left: 50, right: 12, height: lower, bottom: bottom + (panes.length - 1 - i) * (lower + gap) }))]
  const line = (id: string, data: Values, colour: string, over: Option = {}) => ({ id, name: id, type: 'line', data, symbol: 'none', lineStyle: { color: colour, width: 1.3 }, itemStyle: { color: colour }, ...over })
  const pane = (name: string) => { const i = panes.indexOf(name) + 1; return { xAxisIndex: i, yAxisIndex: i } }
  const title = (text: string, i: number) => ({ type: 'text', left: 54, bottom: bottom + (panes.length - 1 - i) * (lower + gap) + lower + 1, style: { text, fill: C.ink3, fontSize: 11.5, fontFamily: 'Geist Variable' }, silent: true })
  const label: Record<string, string> = { volume: 'Volume', rsi: 'RSI (14 days)', macd: 'MACD' }
  return {
    grid: grids, legend: legend({ data: [d.label, ...(show.ma ? ['20-day average', '50-day average', '200-day average'] : []), ...(show.bands ? ['Bollinger upper', 'Bollinger lower'] : [])] }), graphic: panes.map((p, i) => title(label[p], i)),
    axisPointer: { link: [{ xAxisIndex: 'all' }] },
    dataZoom: [...zoom({ xAxisIndex: grids.map((_, i) => i), start, end: 100 }), slider({ xAxisIndex: grids.map((_, i) => i), start, end: 100 })],
    xAxis: grids.map((_, i) => ({ ...dates(x), gridIndex: i, boundaryGap: true, axisLabel: { ...dates(x).axisLabel, show: i === grids.length - 1 }, axisLine: { lineStyle: { color: C.line } }, axisPointer: { label: { show: i === grids.length - 1, formatter: (p: Option) => day(p.value) } } })),
    yAxis: grids.map((_, i) => ({ ...values(i ? '' : unit), gridIndex: i, splitNumber: i ? 2 : 5, ...(i && { axisLabel: { formatter: (v: number) => (Math.abs(v) >= 1000 ? `${Math.round(v / 1000)}k` : `${v}`) }, ...(panes[i - 1] === 'rsi' && { min: 0, max: 100, interval: 35, splitNumber: 2 }) }) })),
    tooltip: { trigger: 'axis', axisPointer: crosshair, position: (point: number[], _p: unknown, _e: unknown, _r: unknown, size: { viewSize: number[] }) => (point[0] < size.viewSize[0] / 2 ? { top: 44, right: 16 } : { top: 44, left: 58 }), formatter: (p: Option[]) => { const i = p[0].dataIndex; return tip(day(x[i]), [{ name: 'Open', value: withUnit(d.open[i], unit) }, { name: 'High', value: withUnit(d.high[i], unit) }, { name: 'Low', value: withUnit(d.low[i], unit) }, { name: 'Close', value: withUnit(d.close[i], unit), colour: d.close[i] >= d.open[i] ? C.up : C.down },
      ...(show.ma ? [{ name: '20-day average', value: withUnit(d.ma20[i], unit), colour: C.scenario }, { name: '50-day average', value: withUnit(d.ma50[i], unit), colour: C.india }, { name: '200-day average', value: withUnit(d.ma200[i], unit), colour: C.legacy }] : []),
      { name: 'Volume', value: d.volume[i] ? num(d.volume[i], 0) : 'n/a' }, ...(show.rsi ? [{ name: 'RSI', value: num(d.rsi[i], 1) }] : []), ...(show.macd ? [{ name: 'MACD', value: num(d.macd[i], 2) }] : [])]) } },
    series: [
      { id: 'candles', name: d.label, type: 'candlestick', data: x.map((_, i) => [d.open[i], d.close[i], d.low[i], d.high[i]]), itemStyle: { color: C.up, color0: C.down, borderColor: C.up, borderColor0: C.down }, barMaxWidth: 11, large: false, ...(show.events && { markLine: { symbol: 'none', silent: true, animation: false, data: eventLines(x, d.events) } }) },
      ...(show.ma ? [line('20-day average', d.ma20, C.scenario), line('50-day average', d.ma50, C.india), line('200-day average', d.ma200, C.legacy)] : []),
      ...(show.bands ? [line('Bollinger upper', d.bb_upper, C.neutral, { lineStyle: { color: C.neutral, width: 1, type: [3, 3] } }), line('Bollinger lower', d.bb_lower, C.neutral, { lineStyle: { color: C.neutral, width: 1, type: [3, 3] } })] : []),
      { id: 'volume', name: 'Volume', type: 'bar', data: d.volume, itemStyle: { color: C.muted }, ...pane('volume') },
      ...(show.rsi ? [line('RSI', d.rsi, C.forecast, { ...pane('rsi'), markLine: { symbol: 'none', silent: true, data: [{ yAxis: 70 }, { yAxis: 30 }], label: { show: false }, lineStyle: { color: C.lineStrong, type: [3, 3] } } })] : []),
      ...(show.macd ? [{ id: 'hist', name: 'Histogram', type: 'bar', data: d.macd_hist.map((v) => ({ value: v, itemStyle: { color: (v ?? 0) >= 0 ? pick('#2a7f63', '#6cc3a5') : pick('#8f4a43', '#e39a92') } })), ...pane('macd') }, line('MACD', d.macd, C.forecast, pane('macd')), line('Signal', d.macd_signal, C.scenario, pane('macd'))] : []),
    ],
  }
}
export const role = (name: string) => ROLE[name] ?? C.neutral
