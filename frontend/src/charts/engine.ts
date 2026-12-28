import { BarChart, CandlestickChart, CustomChart, EffectScatterChart, HeatmapChart, LineChart, LinesChart, MapChart, ParallelChart, PieChart, SankeyChart, ScatterChart } from 'echarts/charts'
import { AxisPointerComponent, DataZoomComponent, GeoComponent, GraphicComponent, GridComponent, LegendComponent, MarkAreaComponent, MarkLineComponent, MarkPointComponent, ParallelComponent, TooltipComponent, VisualMapComponent } from 'echarts/components'
import * as echarts from 'echarts/core'
import { LabelLayout, UniversalTransition } from 'echarts/features'
import { CanvasRenderer } from 'echarts/renderers'
import { C, pick, SERIES } from '../lib/palette'

echarts.use([BarChart, CandlestickChart, CustomChart, EffectScatterChart, HeatmapChart, LineChart, LinesChart, MapChart, ParallelChart, PieChart, SankeyChart, ScatterChart,
  AxisPointerComponent, DataZoomComponent, GeoComponent, GraphicComponent, GridComponent, LegendComponent, MarkAreaComponent, MarkLineComponent, MarkPointComponent, ParallelComponent, TooltipComponent, VisualMapComponent,
  LabelLayout, UniversalTransition, CanvasRenderer])

const axis = {
  axisLine: { lineStyle: { color: C.lineStrong } }, axisTick: { show: false }, axisLabel: { color: C.ink3, fontSize: 12, hideOverlap: true },
  splitLine: { lineStyle: { color: C.line, width: 1 } }, nameTextStyle: { color: C.ink3, fontSize: 12 },
}
echarts.registerTheme('gc', {
  color: SERIES, backgroundColor: 'transparent',
  textStyle: { fontFamily: "'Geist Variable', system-ui, sans-serif", color: C.ink2, fontSize: 12 },
  categoryAxis: { ...axis, splitLine: { show: false } }, valueAxis: { ...axis, axisLine: { show: false } }, logAxis: { ...axis, axisLine: { show: false } }, timeAxis: { ...axis, splitLine: { show: false } },
  legend: { textStyle: { color: C.ink2, fontSize: 12.5 }, inactiveColor: C.muted, pageTextStyle: { color: C.ink3 }, pageIconColor: C.ink2, pageIconInactiveColor: C.lineStrong },
  tooltip: { backgroundColor: pick('rgba(19,27,38,0.96)', 'rgba(255,255,255,0.97)'), borderColor: C.lineStrong, borderWidth: 1, padding: [10, 12], textStyle: { color: C.ink, fontSize: 13 }, extraCssText: `border-radius:8px;box-shadow:0 10px 30px ${pick('rgba(0,0,0,.45)', 'rgba(15,26,40,.16)')};max-width:340px;white-space:normal;` },
})

export { echarts }
