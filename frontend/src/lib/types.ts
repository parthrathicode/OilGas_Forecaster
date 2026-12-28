export type Direction = 'Bullish' | 'Bearish' | 'Neutral'
export type Fuel = 'petrol' | 'diesel'
type Series = (number | null)[]

export interface Stage { key: string; label: string; state: 'waiting' | 'running' | 'done' | 'failed'; detail: string; seconds: number | null }
export interface Status {
  ready: boolean; news_ready: boolean; offline: boolean; stages: Stage[]; refreshing?: boolean; error?: string
  live?: boolean; any_live?: boolean; last_price_date?: string; fetched_at?: string; snapshot_at?: string; news_live?: boolean; news_at?: string
  series?: { key: string; label: string; live: boolean; last: string }[]
}
export interface Quote { key: string; label: string; unit: string; value: number; change: number; spark: number[]; live: boolean }
export interface NewsTop { title: string; source: string; link: string; published: string; direction: Direction; risk_score: number; event: string }
export interface NewsSummary { risk: number; level: string; description: string; bullish: number; bearish: number; neutral: number; count: number; live: boolean; top: NewsTop[] }
export interface Overview {
  date: string; quotes: Quote[]; spot: number; basket: number
  forecast: { day30: number; change: number; lo80: number; hi80: number; lo95: number; hi95: number; volatility: number; volatility_rank: number }
  news: NewsSummary | null; pump: Record<Fuel, number>; linked: Record<Fuel, number>
  outlook: { month12: number; lo80: number; hi80: number }
  history: { date: string[]; price: number[] }; accuracy: { error1: number; error30: number; direction30: number; inside95: number; news: number }
  path: { date: string[]; projected: number[]; predicted: Series; median: number[]; lo80: number[]; hi80: number[]; lo95: number[]; hi95: number[] }
}
export interface ChartEvent { date: string; label: string }
export interface Candles {
  symbol: string; label: string; date: string[]; open: number[]; high: number[]; low: number[]; close: number[]; volume: Series
  ma20: Series; ma50: Series; ma200: Series; bb_upper: Series; bb_lower: Series; rsi: Series; macd: Series; macd_signal: Series; macd_hist: Series; atr: Series; events: ChartEvent[]
}
export interface Matrix { labels: string[]; matrix: number[][] }
export interface MarketContext {
  date: string[]; price: number[]; realised: Series; ovx: Series; drawdown: Series; regime: number[]; regime_labels: string[]; regime_now: number; spread: Series
  gpr: { date: string[]; value: Series }; risk_index: number; ovx_now: number; realised_now: number; correlation: Record<string, Matrix>; events: ChartEvent[]
}
export interface ShortForecast {
  spot: number; origin: string; dates: string[]; risk: number | null; levels: number[]; quantiles: number[][]; projected: number[]
  history: { date: string[]; price: number[]; predicted: Series }
  members: { key: string; label: string; weight: number; path: number[]; projected: number[] }[]; simulated: number[][]; projected_change: number[]; daily_change: number[]; daily_sigma: number[]
  probability: Record<'up' | 'up10' | 'down10' | 'up5_7d' | 'down5_7d', number>
  density: Record<string, { price: number[]; density: number[] }>; volatility: number
  drivers: { feature: string; label: string; effect: number }[]; sensitivity: { risk: number; lo: number; hi: number }[]
  attention: { date: string[]; weight: number[] }; market_risk: number; news_risk: number | null; trained_to: string; stack_total: number
}
export interface LongForecast {
  spot: number; date: string[]; price: number[]; path: number[]; q2_5: number[]; q10: number[]; q25: number[]; q75: number[]; q90: number[]; q97_5: number[]
  history: { date: string[]; price: number[]; predicted: Series; real: Series }; yearly: { year: number; price: number; lo: number; hi: number }[]
  features: { name: string; label: string; value: number; importance: number }[]
  skill: Record<string, { skill: number; mape: number; coverage: number; independent: number }>; trained_to: string
}
export interface Entity { name: string; kind: string; lon: number | null; lat: number | null; country: string | null }
export interface Headline {
  title: string; source: string; topic: string; link: string; published: string; coverage: number; weight: number
  sentiment: string; confidence: number; risk_score: number; risk_level: string; direction: Direction
  direction_probabilities: Record<Direction, number> | null; direction_confidence: number | null; impact: string; drivers: string[]
  event: string; event_severity: number; mechanism: string; entities: Entity[]; reasoning: string
}
export interface Story { headline: string; event: string; count: number; articles: number; risk: number; direction: Direction; entities: string[]; ids: number[] }
export interface Place extends Entity { count: number; risk: number; net: number; headlines: string[] }
export interface News {
  headlines: Headline[]; stories: Story[]; places: Place[]; aggregate_risk: number; risk_level: string; unweighted_risk: number; high_risk_count: number; total_analyzed: number
  bullish: number; bearish: number; neutral: number; tone: Record<string, number>; events: Record<string, number>; drivers: Record<string, number>; sources: Record<string, number>
  half_life_hours: number; live: boolean; engine: string; newest: string | null; gauge: NewsSummary
}
export interface Analysis extends Omit<Headline, 'title' | 'source' | 'topic' | 'link' | 'published' | 'coverage' | 'weight'> {
  headline: string; probabilities: Record<'positive' | 'negative' | 'neutral', number>; words: { word: string; effect: number }[]; engine: string
}
export interface WorldMap {
  producers: { year: number; unit: string; source: string; items: Record<string, number> }; importers: { year: number; unit: string; source: string; items: Record<string, number> }
  world_supply_mbd: { value: number; period: string; source: string }
  chokepoints: { unit: string; source: string; quarters: string[]; items: { name: string; lon: number; lat: number; flow: number[]; role: string }[] }
  routes: { name: string; path: [number, number][]; through: string; india?: boolean }[]; routes_note: string; country_notes: Record<string, string>
  news: Place[]; news_live: boolean; suppliers: { period: string; total_mbd: number; items: { country: string; mbd: number }[]; source: string }
  imports: { year: string; million_tonnes: number; mbd: number; bill_usd_bn: number; dependence_pct: number; source: string }; retrieved: string
}
export type Breakdown = Record<string, number> & { total: number }
export interface IndiaData {
  base: { wti: number; brent: number; fx: number; spread: number; basket: number }
  linked: { breakdown: Record<Fuel, Breakdown>; estimated_petrol_inr: number; estimated_diesel_inr: number; crude_inr_per_litre: number }
  pump: Record<Fuel, Breakdown>; passthrough: Record<Fuel, { per_usd: number; per_inr: number }>
  bill: { usd_billion: number; inr_lakh_crore: number }; bill_per_usd: { usd_billion: number; inr_crore: number }; bill_per_inr: number
  processing: Record<Fuel, number>; litres_per_barrel: number
  params: Record<Fuel, { processing: number; excise: number; dealer: number; vat_rate: number; cess: number; retail: number; vat_amount: number; base_before_excise: number }>
  heatmap: { basket: number[]; fx: number[]; petrol: number[][]; diesel: number[][] }
  outlook: { date: string[]; petrol: number[][]; diesel: number[][]; projected: Record<Fuel, number[]> }; linked_history: { date: string[]; petrol: number[]; diesel: number[]; predicted: Record<Fuel, Series> }; fx_history: { date: string[]; value: number[] }
  reference: {
    retrieved: string; pump: { city: string; effective: string; confirmed: string; source: string; note: string }; calibration_year: { label: string; source: string }
    basket: { date: string; usd: number; month_average: number; source: string }; imports: WorldMap['imports']; suppliers: WorldMap['suppliers']
    history: { columns: string[]; rows: [string, number, number, number, number, number][]; source: string }
    excise_history: { date: string; petrol: number; diesel: number; note: string }[]; revisions_2026: { date: string; petrol: number; diesel: number }[]
  }
}
export interface Control { key: string; min: number; max: number; step: number; unit: string; label: string; help: string }
export type ScenarioValues = Record<string, number>
export interface Outcome { wti: number; brent: number; basket: number; fx: number; petrol: number; diesel: number; crude_inr_litre: number; import_bill: number; import_bill_inr: number }
export interface ScenarioConfig {
  controls: Control[]; assumptions: Control[]; default: ScenarioValues; presets: { key: string; title: string; text: string; values: ScenarioValues }[]
  comparison: { key: string; title: string; simulated: Outcome; change_pct: Outcome; risk_level: string }[]; world_supply: number
}
export interface ScenarioResult {
  inputs: ScenarioValues; effect: { log_move: number; supply_pct: number; demand_pct: number; contributions: Record<string, number>; capped: boolean }
  median: number[]; lower: number[]; upper: number[]; baseline_path: number[]; projected: number[]; baseline_projected: number[]; dates: string[]; spot: number; history: { date: string[]; price: number[]; predicted: Series }
  baseline: Outcome; simulated: Outcome; change_pct: Outcome; implied_volatility: number; risk_level: string; heatmap: { supply: number[]; demand: number[]; wti: number[][] }
}

/* Model Lab reports (written by src/training) */
export interface PointMetrics { n: number; mae: number; mse: number; rmse: number; mape: number; smape: number; r2: number; bias: number; direction: number; mase: number; skill_rmse: number; skill_mae: number; skill_log?: number; dm_p?: number | null }
export interface IntervalReport { coverage: number[]; width: number[]; winkler: number[]; pinball: number[]; mean_coverage: number }
export interface SeriesReport { date: string[]; origin: number[]; actual: number[]; v4: number[]; v3: number[]; lo95: number[]; lo80: number[]; hi80: number[]; hi95: number[] }
export interface Crisis {
  key: string; label: string; origin: string; origin_price: number; history: { date: string[]; price: number[] }; date: string[]; actual: number[]; v4: number[]; projected: number[]; v3: number[]
  lo80: number[]; hi80: number[]; lo95: number[]; hi95: number[]; move: number; mape_v4: number; mape_v3: number; mape_rw: number; inside95: number
}
export interface ShortLab {
  protocol: { train_start: string; dev_end: string; test_start: string; test_end: string; folds: [string, string][]; n_train: number; n_test: number; n_test_full: number; gap_days: number; n_features: number }
  names: Record<string, string>; metric_help: Record<string, string>; weights: Record<string, number>; metrics: Record<string, Record<string, PointMetrics>>
  curves: Record<string, Record<string, number[]>>
  direction_test: { hit_rate: number; p: number; independent: number; always_up: number }; intervals: Record<string, IntervalReport>; pinball_ratio: number[]
  calibration: { levels: number[]; observed: Record<string, number[]> }
  big_move: Record<string, { threshold: number; auc: number; brier: number; brier_skill: number; event_rate: number; training_rate: number; fpr: number[]; tpr: number[]; reliability: Record<string, number>[] }>
  series: Record<string, SeriesReport>; qq: Record<string, { normal: number[]; observed: number[] }>
  rolling: { date: string[]; ensemble: number[]; v3_lstm: number[]; random_walk: number[]; coverage: number[]; window: number }
  leaderboard: { model: string; key: string; folds: (number | null)[]; score: number; pooled: number; weight: number }[]
  density_leaderboard: { model: string; key: string; folds: number[]; coverage80: number | null; coverage95: number | null; score: number }[]
  overfitting: { model: string; train: number; development: number; test: number }[]; crises: Crisis[]
  learning_curves: Record<string, { train: number[]; val: number[]; lr?: number[] }>; parameters: Record<string, number>
  shap: { features: { feature: string; label: string; importance: number; values: number[]; rank: number[] }[]; correlation: number }
  ridge_coefficients: { feature: string; label: string; value: number }[]
  har: { names: string[]; horizons: number[]; elasticity: number[][]; std_effect: number[][] }
  optuna: { number: number; value: number | null; state: string; params: Record<string, string | number> }[]
}
export interface LongLab {
  horizons: number[]; features: Record<string, string>; model_share: number; selection_end: string; first_origin: string; last_origin: string; n_origins: number
  selection: { model: string; share: number; development: number; test: number; selected: boolean }[]
  metrics: Record<string, { v4: PointMetrics; v3: PointMetrics; v3_raw: PointMetrics; random_walk: PointMetrics; n: number; independent: number }>
  coverage: Record<string, Record<string, { coverage: number }>>; series: Record<string, { date: string[]; actual: number[]; v4: number[]; v3: number[]; origin: number[] }>
}
export interface AccuracyReport { period: [string, string]; days: number; always_up: Record<string, number>; models: { key: string; model: string; scores: Record<string, PointMetrics> }[] }
export interface ClassReport { precision: number; recall: number; f1: number; support: number }
export interface NlpReport { n: number; accuracy: number; accuracy_ci: [number, number]; macro_f1: number; confusion: number[][]; per_class: Record<Direction, ClassReport>; roc?: Record<string, { auc: number; fpr: number[]; tpr: number[] }>; confidence?: { edges: number[]; correct: number[]; wrong: number[] } }
export interface NlpLab {
  classes: Direction[]; search: { C: number; general_weight: number; prior: number; accuracy: number; macro_f1: number }[]; best: { C: number; general_weight: number; prior: number; accuracy: number; macro_f1: number }
  independent: Record<string, NlpReport>; curated: Record<string, NlpReport>; mcnemar: { only_v4: number; only_v3: number; p: number }
  examples: { text: string; label: Direction; v4: Direction; confidence: number; correct: boolean }[]; counts: Record<string, number>; train_distribution: Record<Direction, number>
}
export interface DataReport {
  series: { key: string; symbol: string; label: string; unit: string; first: string; last: string; rows: number; quality: Record<string, number> }[]
  stationarity: Record<string, { adf_stat: number; adf_p: number; kpss_stat: number; kpss_p: number; verdict: string }>; training_rows: number; training_last: string; long_first: string
  features: { name: string; group: string; label: string }[]; signal: { feature: string; group: string; label: string; direction: number; size: number }[]
  correlation: Matrix; test_start: string; manifest: { version: string; trained_on: string; short_term: { train_start: string; train_end: string; n_train: number }; long_term: { trained_to: string; origins: number } }
}
export interface ChatChart {
  type: 'line' | 'fan' | 'bar' | 'bars' | 'compare'; title: string; unit: string; x: (string | number)[]; values?: number[]; diverging?: boolean
  series?: { name: string; role: string; values: number[] }[]; history?: { date: string[]; price: number[]; predicted?: Series }; projected?: number[]
  median?: number[]; lo80?: number[]; hi80?: number[]; lo95?: number[]; hi95?: number[]; baseline?: number[]; scenario?: number[]; lo?: number[]; hi?: number[]
}
export interface ChatReply { markdown: string; topic: string; chart: ChatChart | null; suggestions: string[]; link: string | null; engine: string }
