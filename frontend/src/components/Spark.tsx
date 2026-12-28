export function Spark({ values, colour, width = 120, height = 34 }: { values: number[]; colour: string; width?: number; height?: number }) {
  const lo = Math.min(...values), hi = Math.max(...values)
  const points = values.map((v, i) => `${((i / (values.length - 1)) * (width - 6) + 1).toFixed(1)},${(height - 4 - ((v - lo) / (hi - lo || 1)) * (height - 8)).toFixed(1)}`)
  const [x, y] = points.at(-1)!.split(',')
  return <svg viewBox={`0 0 ${width} ${height}`} width={width} height={height} aria-hidden="true" className="max-w-full"><polyline points={points.join(' ')} fill="none" stroke={colour} strokeWidth="1.5" strokeLinejoin="round" /><circle cx={x} cy={y} r="2.4" fill={colour} /></svg>
}
