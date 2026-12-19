import { describe, it } from 'node:test'
import assert from 'node:assert/strict'
import { Axis, Box, Plane, Polygon, Pos, Sketch, Wire } from '../src/index.ts'
import { applyForgeFillets } from '../src/forge/fillet.ts'

/**
 * Rounded-front U-stem (X in [-5.8, 5.8], Y in [-5.6, 7.1], Z in [0, 7], front R=2.5)
 * under an overhanging cap (X in [-6.5, 6.5], Y in [-6.5, 7.1], Z in [7, 8]).
 * The concave ledge at Z=7 has width 0.70 mm on ±X and 0.90 mm on -Y.
 */
function makeOverhangingButton() {
  const rawStem = Box(11.6, 12.7, 7).moved(Pos(0, 0.75, 3.5))
  const stem = rawStem.fillet(
    rawStem
      .edges()
      .filter((e) => Math.abs(e.start.z - e.end.z) > 6 && e.center().y < -5),
    2.5,
  )
  const cap = Box(13.0, 13.6, 1).moved(Pos(0, 0.3, 7.5))
  const part = stem.fuse(cap)
  const ledgeFace = [...part.faces()].find(
    (f) => f.isPlanar && Math.abs(f.center().z - 7) < 1e-3 && f.normalAt().z < -0.99,
  )
  assert.ok(ledgeFace, 'ledgeFace at Z=7 must exist')
  const concaveLoop = [...ledgeFace.edges()].filter((e) => e.convexity === 'concave')
  return { part, ledgeFace, concaveLoop }
}

describe('Kernos Forge open circular arcs & mixed straight+arc tangent chains', () => {
  it('applies an asymmetric overflowing concave chamfer around a mixed straight+arc U-loop', () => {
    const { part, ledgeFace, concaveLoop } = makeOverhangingButton()
    assert.equal(concaveLoop.length, 5, 'expected 3 lines + 2 quarter-circle arcs')

    const beforeVol = part.volume
    const res = part.chamfer(concaveLoop, 0.721, { length2: 0.875, reference: ledgeFace })

    assert.equal(res.isValid(), true, 'result must be valid')
    assert.equal([...res.solids()].length, 1, 'result must remain a single solid')
    const bb = res.bbox()
    assert.ok(Math.abs(bb.min.x - -6.5) < 1e-3, `min.x must stay at -6.5, got ${bb.min.x}`)
    assert.ok(Math.abs(bb.max.x - 6.5) < 1e-3, `max.x must stay at 6.5, got ${bb.max.x}`)
    assert.ok(Math.abs(bb.min.y - -6.5) < 1e-3, `min.y must stay at -6.5, got ${bb.min.y}`)
    const added = res.volume - beforeVol
    assert.ok(added > 9 && added < 13, `expected ~11 mm3 added volume, got ${added}`)
  })

  it('applies an overflowing concave fillet around a mixed straight+arc U-loop', () => {
    const { part, concaveLoop } = makeOverhangingButton()
    const beforeVol = part.volume
    const res = part.fillet(concaveLoop, 0.85)

    assert.equal(res.isValid(), true, 'result must be valid')
    assert.equal([...res.solids()].length, 1, 'result must remain a single solid')
    const bb = res.bbox()
    assert.ok(Math.abs(bb.min.x - -6.5) < 1e-3, `min.x must stay at -6.5, got ${bb.min.x}`)
    assert.ok(Math.abs(bb.max.x - 6.5) < 1e-3, `max.x must stay at 6.5, got ${bb.max.x}`)
    assert.ok(res.volume > beforeVol + 3, 'fillet must add concave spandrel volume')
  })

  it('applies an overflowing convex chamfer on a rounded-corner rim near a pocket', () => {
    const base = Box(20, 20, 10).moved(Pos(0, 0, 5))
    const vert = base.edges().filter((e) => Math.abs(e.start.z - e.end.z) > 9)
    const rounded = base.fillet(vert, 3)
    // Cut a pocket leaving a narrow 1.2 mm rim at the top, then chamfer the outer rim by 1.5 mm
    const pocket = Polygon([-7.6, -7.6], [7.6, -7.6], [7.6, 7.6], [-7.6, 7.6])
      .on(new Plane([0, 0, 10], [1, 0, 0], [0, 0, 1]))
      .extrude(-4)
    const hollowed = rounded.cut(pocket)
    const topFace = [...hollowed.faces()].find(
      (f) => f.isPlanar && Math.abs(f.center().z - 10) < 1e-3 && f.normalAt().z > 0.99,
    )!
    const outerRim = [...topFace.edges()].filter((e) => {
      const c = e.center()
      return Math.max(Math.abs(c.x), Math.abs(c.y)) > 8.5
    })
    assert.equal(outerRim.length, 8, 'expected 4 straight + 4 corner arcs on outer rim')

    const beforeVol = hollowed.volume
    const res = hollowed.chamfer(outerRim, 1.5)
    assert.equal(res.isValid(), true, 'result must be valid')
    assert.equal([...res.solids()].length, 1, 'single solid')
    assert.ok(res.volume < beforeVol - 20, 'convex chamfer must remove rim volume')
  })

  it('applies an overflowing convex fillet on a rounded-corner rim near a pocket', () => {
    const base = Box(20, 20, 10).moved(Pos(0, 0, 5))
    const vert = base.edges().filter((e) => Math.abs(e.start.z - e.end.z) > 9)
    const rounded = base.fillet(vert, 3)
    const pocket = Polygon([-7.6, -7.6], [7.6, -7.6], [7.6, 7.6], [-7.6, 7.6])
      .on(new Plane([0, 0, 10], [1, 0, 0], [0, 0, 1]))
      .extrude(-4)
    const hollowed = rounded.cut(pocket)
    const topFace = [...hollowed.faces()].find(
      (f) => f.isPlanar && Math.abs(f.center().z - 10) < 1e-3 && f.normalAt().z > 0.99,
    )!
    const outerRim = [...topFace.edges()].filter((e) => {
      const c = e.center()
      return Math.max(Math.abs(c.x), Math.abs(c.y)) > 8.5
    })

    const beforeVol = hollowed.volume
    const res = hollowed.fillet(outerRim, 1.5)
    assert.equal(res.isValid(), true, 'result must be valid')
    assert.equal([...res.solids()].length, 1, 'single solid')
    assert.ok(res.volume < beforeVol - 10, 'convex fillet must remove rim volume')
  })

  it('builds equal-radius spherical corners (radius === rEdge) via Kernos Forge', () => {
    const h = Box(20, 80, 18)
    const longEdges = h.edges().filter((e) => e.length > 70)
    const rh = h.fillet(longEdges, 3)
    const cap = [...rh.faces()].find((f) => f.isPlanar && f.normalAt().y > 0.99)!
    const capEdges = [...cap.edges()]
    assert.equal(capEdges.length, 8, 'expected 4 straight + 4 R=3 corner arcs')

    const ops = {
      copyPart: (p: any) => p._like(p._copyBrep()),
      makeWireRaw: (es: any) => (Wire as any)._raw(es),
      makeSketchFromWires: (ws: any, pl: any) => (Sketch as any)._fromWires(ws, pl),
    }
    const forged = applyForgeFillets(
      rh,
      ops,
      capEdges,
      capEdges.map(() => 3),
      0.5,
    )
    assert.ok(forged !== null, 'Kernos Forge must handle radius === rEdge spherical corners')
    assert.equal(forged.isValid(), true, 'forged result must be valid')
    assert.equal([...forged.solids()].length, 1, 'single solid')
    assert.ok(forged.volume < rh.volume - 100, 'spherical-corner cap fillet must remove rim volume')
  })

  it('fillets overflowing concave elliptical-arc + straight tangent chains on a thin plate', () => {
    let bracket = Box(40, 2, 20).moved(Pos(0, 62, 20))
    const cornerEdges = [...bracket.edges()].filter((e) => {
      const m = e.center()
      return Math.abs(Math.abs(m.x) - 20) < 0.1 && Math.abs(m.y - 62) < 0.1
    })
    bracket = bracket.fillet(cornerEdges, 3)

    const angleDeg = (Math.atan2(0.371573, 0.928404) * 180) / Math.PI
    let handle = Box(20, 120, 18)
    const hCornerEdges = [...handle.edges()].filter((e) => {
      const m = e.center()
      return Math.abs(Math.abs(m.x) - 10) < 0.1 && Math.abs(m.y) < 0.1
    })
    handle = handle.fillet(hCornerEdges, 3)
    handle = handle.moved(Pos(0, 50, 0)).rotate(Axis.X, angleDeg).moved(Pos(0, 63, 20))
    handle = handle.cut(Box(60, 100, 100).moved(Pos(0, 13, 20)))

    const cutter = Box(60, 60, 20)
      .moved(Pos(0, 0, -10))
      .rotate(Axis.X, angleDeg)
      .moved(Pos(0, 63, 10.305943))
    const part = bracket.fuse(handle).cut(cutter)

    const jointEdges = [...part.edges()].filter((e) => {
      const m = e.center()
      return Math.abs(m.y - 63) < 0.1 && e.convexity === 'concave'
    })
    assert.equal(jointEdges.length, 7, 'expected 4 elliptical arcs + 3 straight edges')

    const res = part.fillet(jointEdges, 3)
    assert.equal(res.isValid({ strict: true }), true, 'result must be strictly valid')
    assert.equal([...res.solids()].length, 1, 'single solid')
    assert.ok(res.volume > part.volume + 60, 'concave joint fillet must add fillet volume')
  })

  it('chamfers an L-bracket perimeter with a sharp mitered inner corner (no curved bspline patch)', () => {
    // 7-vertex L-polygon (includes a collinear split vertex along the bottom edge)
    const part = Polygon(
      [-19.243138, -62.188564],
      [23.681848, -62.188564],
      [23.681848, 79.604604],
      [-19.243138, 79.604604],
      [-19.243138, -10.727941],
      [-87.712204, -10.727941],
      [-87.712204, -62.188564],
    ).extrude(-142.4193)
    const topCap = [...part.faces()].find((f) => f.normalAt().z > 0.9)!
    const capEdges = [...topCap.edges()]
    assert.equal(capEdges.length, 7)

    const equalRes = part.chamfer(capEdges, 8.7927, { propagate: false })
    assert.equal(equalRes.isValid({ strict: true }), true, 'equal chamfer must be strictly valid')
    assert.equal(
      [...equalRes.faces()].filter((f) => f.geomType !== 'plane').length,
      0,
      'planar L-cap chamfer must not introduce curved bspline corner patches',
    )

    const twoDistRes = part.chamfer(capEdges, 8.7927, { length2: 4.5, reference: topCap, propagate: false })
    assert.equal(twoDistRes.isValid({ strict: true }), true, 'two-distance chamfer must be strictly valid')
    assert.equal(
      [...twoDistRes.faces()].filter((f) => f.geomType !== 'plane').length,
      0,
      'two-distance planar L-cap chamfer must not introduce curved bspline corner patches',
    )

    // Pre-chamfer the concave inner vertical edge first (creating a straight bspline edge + two 135° reflex corners),
    // then chamfer the entire 7-edge L-cap perimeter: must still produce 0 curved bspline patches.
    const innerEdge = [...part.edges()].find((e) => e.convexity === 'concave')!
    const preChamfered = part.chamfer([innerEdge], 15, { propagate: false })
    const cap2 = [...preChamfered.faces()].find((f) => f.normalAt().z > 0.9)!
    const edges2 = [...cap2.edges()]
    const seqRes = preChamfered.chamfer(edges2, 9.2472, { propagate: false })
    assert.equal(seqRes.isValid({ strict: true }), true, 'sequential chamfer must be strictly valid')
    assert.equal(seqRes.faces().length, preChamfered.faces().length + edges2.length, 'must add exactly 1 chamfer face per edge (no miter overshoot)')
    assert.equal(
      [...seqRes.faces()].filter((f) => f.geomType !== 'plane').length,
      0,
      'sequential chamfer across 135° reflex corners must not introduce curved bspline patches',
    )
  })

  it('orders concave fuse ops before convex cut ops when chamfering a shelled box in mixed click order', () => {
    let b = Box(140, 128, 109)
    const top = [...b.faces()].find((f) => f.normalAt().z > 0.9)!
    b = b.shell(2, [top])
    const vEdges = [...b.edges()].filter((e) => Math.abs(e.start.z - e.end.z) > 50)
    const outer = vEdges.filter((e) => e.convexity === 'convex')
    const inner = vEdges.filter((e) => e.convexity === 'concave')
    const mixed = [outer[0]!, outer[1]!, outer[2]!, inner[0]!, inner[1]!, inner[2]!, inner[3]!, outer[3]!]

    const chMixed = b.chamfer(mixed, 11.33, { propagate: false })
    const chOrdered = b.chamfer([...inner, ...outer], 11.33, { propagate: false })
    assert.equal(chMixed.isValid({ strict: true }), true, 'mixed-order shell chamfer must be strictly valid')
    assert.equal(chMixed.faces().length, chOrdered.faces().length, 'face count must be order-independent')
    assert.ok(Math.abs(chMixed.volume - chOrdered.volume) < 1e-3, 'volume must be order-independent (no protruding gussets)')
  })

  it('supports patch, mitre, and setback corner styles on 3-edge box chamfers', () => {
    const cube = Box(40, 40, 40)
    const cEdges = [...cube.edges()].filter(
      (e) =>
        Math.hypot(e.start.x - 20, e.start.y - 20, e.start.z - 20) < 0.1 ||
        Math.hypot(e.end.x - 20, e.end.y - 20, e.end.z - 20) < 0.1,
    )
    assert.equal(cEdges.length, 3)
    const patch = cube.chamfer(cEdges, 5, { corners: 'patch', propagate: false })
    const mitre = cube.chamfer(cEdges, 5, { corners: 'mitre', propagate: false })
    const setback = cube.chamfer(cEdges, 5, { setback: 7.5, propagate: false })
    assert.equal(patch.isValid({ strict: true }), true)
    assert.equal(mitre.isValid({ strict: true }), true)
    assert.equal(setback.isValid({ strict: true }), true)
    assert.equal(patch.faces().length, 10)
    assert.equal(mitre.faces().length, 9)
    assert.ok(setback.faces().length > patch.faces().length)
  })
})
