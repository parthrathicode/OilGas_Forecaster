import type { SVGProps } from 'react'

const PATHS = {
  dashboard: 'M4 13h6V4H4zM14 20h6v-9h-6zM4 20h6v-3H4zM14 7h6V4h-6z',
  forecast: 'M3 15l5-4 4 3M12 14l9-8M12 14l9 1M12 14l9 6',
  outlook: 'M4 5h16v15H4zM4 9.5h16M8 3v4M16 3v4M8 16l3-2.5 2 1.5 3.5-3',
  news: 'M4 5h13v14H6a2 2 0 0 1-2-2zM17 9h3v8a2 2 0 0 1-2 2M7.5 9h6M7.5 12.5h6M7.5 16h3.5',
  map: 'M12 3a9 9 0 1 0 0 18 9 9 0 0 0 0-18zM3 12h18M12 3c2.6 2.6 3.8 5.6 3.8 9s-1.2 6.4-3.8 9c-2.6-2.6-3.8-5.6-3.8-9S9.4 5.6 12 3z',
  scenario: 'M4 7h9M17 7h3M4 12h3M11 12h9M4 17h11M19 17h1M15 5v4M9 10v4M17 15v4',
  india: 'M7 4h10M7 8.5h10M7 4h3.5a4.5 4.5 0 0 1 0 9H7l7.5 7',
  lab: 'M9.5 3h5M10.5 3v6L5 18.5A1.7 1.7 0 0 0 6.5 21h11a1.7 1.7 0 0 0 1.5-2.5L13.5 9V3M8 14.5h8',
  accuracy: 'M12 4a8 8 0 1 0 8 8M12 8a4 4 0 1 0 4 4M12 12l7.5-7.5M16.5 4.5v3h3',
  analyst: 'M4 5h16v11H11l-4.5 4V16H4zM8 9h8M8 12h5',
  present: 'M3 4h18M5 4v11h14V4M12 15v5M8.5 20h7M10 7.5l4.5 2.2L10 12z',
  home: 'M4 11l8-7 8 7M6 9.5V20h12V9.5M10 20v-5h4v5',
  menu: 'M4 7h16M4 12h16M4 17h16',
  close: 'M6 6l12 12M18 6L6 18',
  left: 'M14.5 6l-6 6 6 6', right: 'M9.5 6l6 6-6 6', down: 'M6 9.5l6 6 6-6',
  collapse: 'M4 4h16v16H4zM9.5 4v16M16 9.5L13.5 12l2.5 2.5', expandSide: 'M4 4h16v16H4zM9.5 4v16M13.5 9.5L16 12l-2.5 2.5',
  fullscreen: 'M4 9V4h5M15 4h5v5M20 15v5h-5M9 20H4v-5', shrink: 'M9 4v5H4M20 9h-5V4M15 20v-5h5M4 15h5v5',
  image: 'M4 5h16v14H4zM4 16l4.5-4.5 4 4 2.5-2.5 5 4.5M15.5 9.5h.01',
  csv: 'M12 4v10M8 10.5l4 4 4-4M4 19h16', table: 'M4 5h16v14H4zM4 10h16M4 14.5h16M10 10v9',
  sun: 'M12 8a4 4 0 1 0 0 8 4 4 0 0 0 0-8zM12 2.5v2M12 19.5v2M2.5 12h2M19.5 12h2M5.3 5.3l1.4 1.4M17.3 17.3l1.4 1.4M5.3 18.7l1.4-1.4M17.3 6.7l1.4-1.4',
  moon: 'M20 14.2A8 8 0 0 1 9.8 4 8 8 0 1 0 20 14.2z',
  refresh: 'M20 11a8 8 0 0 0-14.3-4L4 9M4 4v5h5M4 13a8 8 0 0 0 14.3 4L20 15M20 20v-5h-5',
  info: 'M12 3a9 9 0 1 0 0 18 9 9 0 0 0 0-18zM12 11v5M12 8h.01', alert: 'M12 4l9 16H3zM12 10v4.5M12 17.5h.01',
  send: 'M5 12h13M12.5 6.5L18 12l-5.5 5.5', search: 'M11 4a7 7 0 1 0 0 14 7 7 0 0 0 0-14zM16 16l4.5 4.5',
  play: 'M8 5l11 7-11 7z', pause: 'M8 5v14M16 5v14', reset: 'M4 5v5h5M4.5 10A8 8 0 1 1 4 13.5',
  up: 'M12 19V6M6.5 11.5L12 6l5.5 5.5', downArrow: 'M12 5v13M6.5 12.5L12 18l5.5-5.5', flat: 'M5 12h14',
  offline: 'M4 4l16 16M8.5 13.5a5 5 0 0 1 3.5-1.4M5 10a10 10 0 0 1 4-2.3M13 7.2A10 10 0 0 1 19 10M12 17.5h.01', external: 'M9 5H5v14h14v-4M13 4h7v7M20 4l-9 9',
  market: 'M6 4v3M6 14v4M4 7h4v7H4zM13 7v2M13 16v4M11 9h4v7h-4zM20 3v3M20 12v4M18 6h4v6h-4z', clean: 'M4 5h16l-6 8v6l-4-2v-4z', brain: 'M5 7h.01M5 17h.01M12 5h.01M12 12h.01M12 19h.01M19 12h.01M5 7l7-2M5 7l7 5M5 7l7 12M5 17l7-12M5 17l7-5M5 17l7 2M12 5l7 7M12 12h7M12 19l7-7',
  merge: 'M4 5c6 0 5 7 11 7h5M4 12h16M4 19c6 0 5-7 11-7M17 9l3 3-3 3', risk: 'M4 17a8 8 0 1 1 16 0M12 17l4-5M4 17h2M18 17h2', check: 'M5 12.5l4.5 4.5L19 7.5', copy: 'M9 9h11v11H9zM5 15H4V4h11v1',
} as const
export type IconName = keyof typeof PATHS

export function Icon({ name, size = 18, ...props }: { name: IconName; size?: number } & SVGProps<SVGSVGElement>) {
  return (
    <svg viewBox="0 0 24 24" width={size} height={size} fill="none" stroke="currentColor" strokeWidth={1.65} strokeLinecap="round" strokeLinejoin="round" aria-hidden="true" {...props}>
      <path d={PATHS[name]} />
    </svg>
  )
}
