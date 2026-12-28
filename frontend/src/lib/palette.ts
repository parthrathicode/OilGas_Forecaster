/** The theme is read once when the page loads. The switch saves the choice and reloads, so every chart is drawn in one theme. */
export const LIGHT = document.documentElement.dataset.theme === 'light'
export const pick = <T,>(dark: T, light: T): T => (LIGHT ? light : dark)
export const switchTheme = () => { localStorage.setItem('gc-theme', LIGHT ? 'dark' : 'light'); location.reload() }

/** Chart colours. The four series hues are validated for colour-blind separation and contrast on `surface` in both themes. */
export const C = pick({
  bg: '#080c12', surface: '#0d131b', raised: '#131b26', line: '#1d2836', lineStrong: '#2d3b4d',
  ink: '#eaf0f6', ink2: '#aab7c6', ink3: '#7f8ea1', muted: '#46566a',
  observed: '#dfe8f2', forecast: '#3e7bfa', scenario: '#d08a1e', india: '#18a999', legacy: '#c65bcf', neutral: '#6b7a8d',
  up: '#35c290', down: '#ec7063', blueInk: '#8fb4ff', amberInk: '#ecb257', tealInk: '#5fd3c6',
}, {
  bg: '#f4f6f9', surface: '#ffffff', raised: '#edf1f6', line: '#dde4ec', lineStrong: '#c1ccd9',
  ink: '#0f1a28', ink2: '#3d4c5e', ink3: '#5c6b7e', muted: '#9aa8b8',
  observed: '#1d2b3d', forecast: '#2f6bea', scenario: '#b8740c', india: '#0f8f80', legacy: '#a83fb2', neutral: '#6b7a8d',
  up: '#127a54', down: '#c5392c', blueInk: '#1f56c9', amberInk: '#8a5600', tealInk: '#0b6f64',
})

export const SERIES = [C.forecast, C.scenario, C.india, C.legacy]
export const ROLE: Record<string, string> = { observed: C.observed, forecast: C.forecast, scenario: C.scenario, india: C.india, legacy: C.legacy, neutral: C.neutral }

/** One hue, from the surface towards full strength (magnitude). */
export const SEQUENTIAL = pick(['#111a27', '#17305c', '#21509c', '#3e7bfa', '#86acff', '#cfe0ff'], ['#eef4ff', '#cfe0ff', '#a3c1ff', '#6f9bf7', '#3464d8', '#1c3f8f'])
/** Two poles with a neutral middle (sign). Blue is negative, amber is positive. */
export const DIVERGING = pick(['#5b91ff', '#2c4f92', '#1b2430', '#7a5318', '#e0a040'], ['#2f62d0', '#a9c3f7', '#eef1f5', '#efcf98', '#a8660a'])

export const RISK_COLOURS: Record<string, string> = pick({ Critical: '#ec7063', Elevated: '#e09a3a', Moderate: '#c9b458', Low: '#4fb79b', Minimal: '#5b91ff' }, { Critical: '#c5392c', Elevated: '#c47a10', Moderate: '#a08a1c', Low: '#2f9478', Minimal: '#2f6bea' })
