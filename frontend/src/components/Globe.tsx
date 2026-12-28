import { geoCircle, geoDistance, geoGraticule10, geoInterpolate, geoOrthographic, geoPath } from 'd3-geo'
import type { Feature, MultiLineString } from 'geojson'
import { useReducedMotion } from 'motion/react'
import { useEffect, useRef } from 'react'
import { feature, merge, mesh } from 'topojson-client'
import { C, pick } from '../lib/palette'
import type { WorldMap } from '../lib/types'

type Topology = Parameters<typeof feature>[0]
let world: Promise<Topology> | null = null
export const loadWorld = () => (world ??= fetch('/world.json').then((r) => { if (!r.ok) throw new Error('map'); return r.json() as Promise<Topology> }).catch((e) => { world = null; throw e }))

/** Turning globe with the oil routes that matter to India and the straits they depend on. Drag to rotate. */
export function Globe({ map, className }: { map: WorldMap; className?: string }) {
  const canvas = useRef<HTMLCanvasElement>(null)
  const still = useReducedMotion()
  useEffect(() => {
    const node = canvas.current!
    const pen = node.getContext('2d')!
    let frame = 0, live = true, visible = true, drag: { x: number; y: number; r: [number, number] } | null = null, last = 0
    let rotation: [number, number] = [-58, -16]
    const start = () => { if (!frame && visible && live) frame = requestAnimationFrame(draw) }
    let draw: (t: number) => void = () => undefined
    const seen = new IntersectionObserver(([e]) => { visible = e.isIntersecting; if (visible) start(); else { cancelAnimationFrame(frame); frame = 0 } })
    seen.observe(node)

    void loadWorld().then((topology) => {
      if (!live) return
      const object = topology.objects.ne_ind as never
      const land = merge(topology as never, (topology.objects.ne_ind as unknown as { geometries: never[] }).geometries)
      const borders = mesh(topology as never, object, (a, b) => a !== b) as MultiLineString
      const india = (feature(topology, object) as unknown as { features: Feature[] }).features.find((f) => f.properties?.NAME === 'India')!
      const lattice = geoGraticule10()
      const routes = map.routes.map((r) => { const legs = r.path.slice(1).map((b, i) => ({ go: geoInterpolate(r.path[i], b), length: geoDistance(r.path[i], b) })); return { ...r, legs, total: legs.reduce((s, l) => s + l.length, 0) } })
      const along = (r: (typeof routes)[number], share: number) => { let d = share * r.total; for (const leg of r.legs) { if (d <= leg.length) return leg.go(d / leg.length); d -= leg.length } return r.path.at(-1)! }

      draw = (time) => {
        frame = 0
        if (time - last < 30 && !drag) { start(); return }
        last = time
        const size = node.clientWidth, ratio = Math.min(devicePixelRatio || 1, 2)
        if (node.width !== Math.round(size * ratio)) { node.width = node.height = Math.round(size * ratio) }
        if (!drag && !still) rotation = [rotation[0] - 0.055, rotation[1]]
        const projection = geoOrthographic().scale(size / 2 - 6).translate([size / 2, size / 2]).rotate([rotation[0], rotation[1]]).clipAngle(90).precision(0.4)
        const path = geoPath(projection, pen), centre: [number, number] = [-rotation[0], -rotation[1]]
        const shape = (o: unknown, fill?: string, stroke?: string, width = 1) => { pen.beginPath(); path(o as never); if (fill) { pen.fillStyle = fill; pen.fill() } if (stroke) { pen.strokeStyle = stroke; pen.lineWidth = width; pen.stroke() } }
        pen.setTransform(ratio, 0, 0, ratio, 0, 0)
        pen.clearRect(0, 0, size, size)
        shape({ type: 'Sphere' }, pick('#0b1119', '#f4f8fd'), C.lineStrong)
        shape(lattice, undefined, 'rgba(125,143,163,.1)', 0.6)
        shape(land, pick('#1c2736', '#d5dee9')); shape(borders, undefined, pick('#0b1119', '#ffffff'), 0.7); shape(india, C.india)
        for (const r of routes) {
          shape({ type: 'LineString', coordinates: r.path }, undefined, r.india ? pick('rgba(95,211,198,.6)', 'rgba(11,111,100,.6)') : pick('rgba(170,183,198,.24)', 'rgba(61,76,94,.28)'), r.india ? 1.4 : 1)
          for (let k = 0; k < 3; k++) { const p = along(r, ((still ? 0.2 : time / (r.total * 52000)) + k / 3) % 1); if (geoDistance(p, centre) < 1.5) { const [x, y] = projection(p)!; pen.beginPath(); pen.arc(x, y, r.india ? 2.3 : 1.6, 0, 7); pen.fillStyle = r.india ? C.ink : C.ink3; pen.fill() } }
        }
        for (const c of map.chokepoints.items) {
          if (geoDistance([c.lon, c.lat], centre) > 1.45) continue
          const flow = c.flow.at(-1)!, lost = flow / c.flow[2] < 0.6
          shape(geoCircle().center([c.lon, c.lat]).radius(1.3 + flow / 7.5)(), lost ? 'rgba(208,138,30,.3)' : 'rgba(62,123,250,.24)', lost ? C.amberInk : C.blueInk, 1.4)
          if (size > 380 && geoDistance([c.lon, c.lat], centre) < 1.15) { const [x, y] = projection([c.lon, c.lat])!; pen.font = "500 12px 'Geist Variable', sans-serif"; pen.lineWidth = 3; pen.strokeStyle = pick('rgba(11,17,25,.85)', 'rgba(255,255,255,.9)'); pen.fillStyle = C.ink; const text = c.name.replace('Strait of ', '').replace(' and SUMED', ''); pen.strokeText(text, x + 13, y - 9); pen.fillText(text, x + 13, y - 9) }
        }
        if (!still || drag) start()
      }
      start()
    }).catch(() => undefined)

    const down = (e: PointerEvent) => { drag = { x: e.clientX, y: e.clientY, r: [...rotation] }; node.setPointerCapture(e.pointerId); start() }
    const move = (e: PointerEvent) => { if (!drag) return; const k = 180 / node.clientWidth; rotation = [drag.r[0] + (e.clientX - drag.x) * k, Math.max(-60, Math.min(60, drag.r[1] - (e.clientY - drag.y) * k))]; start() }
    const up = () => { drag = null; start() }
    node.addEventListener('pointerdown', down); node.addEventListener('pointermove', move); node.addEventListener('pointerup', up); node.addEventListener('pointercancel', up)
    return () => { live = false; cancelAnimationFrame(frame); seen.disconnect(); node.removeEventListener('pointerdown', down); node.removeEventListener('pointermove', move); node.removeEventListener('pointerup', up); node.removeEventListener('pointercancel', up) }
  }, [map, still])
  return <canvas ref={canvas} className={className} style={{ aspectRatio: '1', width: '100%', touchAction: 'pan-y', cursor: 'grab' }} role="img" aria-label="Globe showing oil shipping routes to India and the main chokepoints" />
}
