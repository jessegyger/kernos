// Kernos Forge — Exact analytical solid chamfer engine.
// Builds closed chamfer prism solids and applies them via manifold Booleans
// (`cut` for convex edges, `fuse` for concave edges) when SMLib's native edge
// bevel solver stops at holes, slots, or outer-edge rollovers.

import { ModelingError, _crashOf, _isCrash } from '../kernel.ts'
import { Axis, Plane, Vector } from '../geometry.ts'
import { Line } from '../curves.ts'
import type { Edge, Face, Part } from '../shapes.ts'
import {
  type ForgeOps,
  arcSweepInfo,
  faceMaxSpanAlong,
  findCliffEdge,
  findConcaveMiterCuts,
  isForgePreviewMode,
  isStraightEdge,
  isTangentChainPartner,
  markForgeUsed,
  openAirEndMargin,
  trimConcaveByLedgeWalls,
  trimToolByMiterCuts,
} from './fillet.ts'

interface ForgeChamferOp {
  mode: 'cut' | 'fuse'
  tools: Array<() => Part | null>
  maxVol: number
  rawFuseClip?: { tools: Array<() => Part | null>; faces: readonly Face[] }
}

function edgeFlaresAlong(
  e: Edge,
  fs: readonly Face[],
  endPt: Vector,
  outT: Vector,
): boolean {
  const eId = e._identity()
  const faceIds = new Set(fs.map((f) => f._identity()))
  let hasFlare = false
  for (const v of e.vertices()) {
    if (v.point.sub(endPt).length > 1e-3) continue
    for (const g of v.edges()) {
      if (g._identity() === eId) continue
      if (g.convexity === 'concave') return false
      if (![...g.faces()].some((f) => faceIds.has(f._identity()))) continue
      const otherPt = g.start.sub(endPt).length > g.end.sub(endPt).length ? g.start : g.end
      const gVec = otherPt.sub(endPt)
      const gLen = gVec.length
      if (gLen > 1e-6) {
        const dot = gVec.dot(outT) / gLen
        // A collinear continuation edge along `outT` is not a flared adjacent wall.
        if (dot > 1 - 1e-4) continue
        if (gVec.dot(outT) > 1e-3) hasFlare = true
      }
    }
  }
  return hasFlare
}

function extrudePolygonSection(
  ops: ForgeOps,
  plane: Plane,
  c: Vector,
  x: Vector,
  y: Vector,
  totalLen: number,
  pts: readonly Vector[],
): Part | null {
  const loc = (p: Vector): [number, number, number] => [p.sub(c).dot(x), p.sub(c).dot(y), 0]
  try {
    const segs = pts.map((p, idx) => Line(loc(p), loc(pts[(idx + 1) % pts.length])))
    const wire = ops.makeWireRaw(segs)
    return ops.makeSketchFromWires([wire], Plane.XY).on(plane).extrude(totalLen) as Part
  } catch (err) {
    if (!(err instanceof ModelingError) || _isCrash(err)) throw _crashOf(err)
    return null
  }
}

function buildConvexPlanarChamfer(
  part: Part,
  ops: ForgeOps,
  e: Edge,
  fs: readonly Face[],
  s0: number,
  s1: number,
  edges: readonly Edge[],
  edgeIndex: number,
): ForgeChamferOp | null {
  const c = e.start
  const t = e.end.sub(e.start).normalized()
  const n0 = fs[0].normalAt(c)
  const n1 = fs[1].normalAt(c)

  const w0raw = n0.cross(t).normalized()
  const w0 = w0raw.dot(n1) > 0 ? w0raw.neg() : w0raw
  const w1raw = n1.cross(t).normalized()
  const w1 = w1raw.dot(n0) > 0 ? w1raw.neg() : w1raw

  // Do not cut past a parallel concave shelf edge inside either setback.
  const c0 = findCliffEdge(fs[0], e, c, t, w0, s0)
  const c1 = findCliffEdge(fs[1], e, c, t, w1, s1)
  if ((c0 && c0.convexity === 'concave' && c0.h < s0 - 1e-4) || (c1 && c1.convexity === 'concave' && c1.h < s1 - 1e-4)) {
    return null
  }

  const span0 = faceMaxSpanAlong(fs[0], c, w0)
  const span1 = faceMaxSpanAlong(fs[1], c, w1)

  const bb = part.bbox()
  let minT = Infinity
  let maxT = -Infinity
  for (const px of [bb.min.x, bb.max.x]) {
    for (const py of [bb.min.y, bb.max.y]) {
      for (const pz of [bb.min.z, bb.max.z]) {
        const projT = new Vector(px, py, pz).sub(c).dot(t)
        if (projT < minT) minT = projT
        if (projT > maxT) maxT = projT
      }
    }
  }

  const p0 = c.add(w0.mul(s0))
  const p1 = c.add(w1.mul(s1))
  const outDir = n0.add(n1).normalized()
  const maxS = Math.max(s0, s1)
  const inwardRel = w0.mul(Math.min(s0, span0) * 0.2).add(w1.mul(Math.min(s1, span1) * 0.2))
  let marginStart = openAirEndMargin(part, e.start, t.neg(), inwardRel, e.length)
  let marginEnd = openAirEndMargin(part, e.end, t, inwardRel, e.length)
  if (edgeFlaresAlong(e, fs, e.start, t.neg())) {
    marginStart = Math.max(marginStart, Math.max(0, -minT) + 0.5)
  }
  if (edgeFlaresAlong(e, fs, e.end, t)) {
    marginEnd = Math.max(marginEnd, Math.max(0, maxT - e.length) + 0.5)
  }
  const miterCuts = findConcaveMiterCuts(e, fs, t, edges, edgeIndex, Math.max(maxS * 3, 20))
  for (const mc of miterCuts) {
    if (mc.isStart) {
      marginStart = Math.max(marginStart, mc.extBack)
    } else {
      marginEnd = Math.max(marginEnd, mc.extBack)
    }
  }
  const totalLen = e.length + marginStart + marginEnd

  const x = w0
  const y = t.cross(x)
  const plane = new Plane(c.sub(t.mul(marginStart)), x, t)

  const bevelDir = p0.sub(p1)
  const bevelLen = bevelDir.length
  if (!(bevelLen > 1e-6)) return null
  const bevelUnit = bevelDir.mul(1 / bevelLen)

  const compactPad = Math.min(Math.max(maxS * 0.35, 0.5), 2.5)
  const widePad = Math.max(maxS * 1.25, 1.5)
  const pads = widePad > compactPad + 0.1 ? [compactPad, widePad] : [widePad]
  const ext = Math.min(0.25, maxS * 0.02)

  const tools: Array<() => Part | null> = []
  for (const pad of pads) {
    for (const overshoot of [0, ext]) {
      tools.push(() => {
        const a0 = overshoot > 0 ? p0.add(bevelUnit.mul(overshoot)) : p0
        const a1 = overshoot > 0 ? p1.sub(bevelUnit.mul(overshoot)) : p1
        const b0 = a0.add(n0.mul(pad))
        const b1 = a1.add(n1.mul(pad))
        const cOut = c.add(outDir.mul(pad * 2))
        const raw = extrudePolygonSection(ops, plane, c, x, y, totalLen, [a0, a1, b1, cOut, b0])
        return trimToolByMiterCuts(ops, raw, miterCuts)
      })
    }
  }

  const triArea = 0.5 * p0.sub(c).cross(p1.sub(c)).length
  const volSpan = Math.max(e.length, Math.min(totalLen, maxT - minT))
  return { mode: 'cut', tools, maxVol: Math.max(1e-7, triArea * volSpan) }
}

function buildConcavePlanarChamfer(
  ops: ForgeOps,
  e: Edge,
  fs: readonly Face[],
  s0: number,
  s1: number,
  edges: readonly Edge[],
): ForgeChamferOp | null {
  const c = e.start
  const t = e.end.sub(e.start).normalized()
  const n0 = fs[0].normalAt(c)
  const n1 = fs[1].normalAt(c)

  const w0raw = n0.cross(t).normalized()
  const w0 = w0raw.dot(n1) < 0 ? w0raw.neg() : w0raw
  const w1raw = n1.cross(t).normalized()
  const w1 = w1raw.dot(n0) < 0 ? w1raw.neg() : w1raw

  const span0 = faceMaxSpanAlong(fs[0], c, w0)
  const span1 = faceMaxSpanAlong(fs[1], c, w1)
  if (!(span0 > 1e-4 && span1 > 1e-4)) return null

  // Do not fuse across a parallel concave shelf inside either clamped setback.
  const c0 = findCliffEdge(fs[0], e, c, t, w0, Math.min(s0, span0))
  const c1 = findCliffEdge(fs[1], e, c, t, w1, Math.min(s1, span1))
  if ((c0 && c0.convexity === 'concave' && c0.h < s0 - 1e-4) || (c1 && c1.convexity === 'concave' && c1.h < s1 - 1e-4)) {
    return null
  }

  const p0 = c.add(w0.mul(s0))
  const p1 = c.add(w1.mul(s1))
  const eps = Math.min(0.05, Math.min(s0, s1) * 0.05)
  const b0 = p0.sub(n0.mul(eps))
  const b1 = p1.sub(n1.mul(eps))
  const cIn = c.sub(n0.mul(eps)).sub(n1.mul(eps))

  const x = w0
  const y = t.cross(x)
  const plane = new Plane(c, x, t)
  const triArea = 0.5 * p0.sub(c).cross(p1.sub(c)).length
  const makeRaw = () => extrudePolygonSection(ops, plane, c, x, y, e.length, [p0, p1, b1, cIn, b0])
  return {
    mode: 'fuse',
    tools: [() => trimConcaveByLedgeWalls(ops, makeRaw(), fs, edges)],
    maxVol: Math.max(1e-7, triArea * e.length),
    rawFuseClip: { tools: [makeRaw], faces: fs },
  }
}

function buildCircularEdgeChamfer(
  ops: ForgeOps,
  e: Edge,
  setback: number | Map<string, number>,
  sel: readonly Edge[],
): ForgeChamferOp | null {
  if (e.geomType !== 'circle') return null
  const fs = [...e.faces()]
  if (fs.length !== 2) return null
  const kind = e.convexity
  if (kind !== 'convex' && kind !== 'concave') return null

  const fPlane = fs.find((f) => f.geomType === 'plane')
  const fCyl = fs.find((f) => f.geomType === 'cylinder')
  if (!fPlane || !fCyl) return null

  const sPlane = typeof setback === 'number' ? setback : setback.get(fPlane._identity())
  const sCyl = typeof setback === 'number' ? setback : setback.get(fCyl._identity())
  if (sPlane === undefined || sCyl === undefined || !(sPlane > 1e-6 && sCyl > 1e-6)) return null

  const center = e.arcCenter
  const rEdge = e.radius
  if (!(rEdge > 1e-4)) return null

  const eAxis = e.normal.normalized()
  const near = 1e-6 * Math.max(rEdge, 1)
  for (const f of fs) {
    const placement = f._surfaceInfo().placement
    if (!(Math.abs(new Vector(placement.z_dir).normalized().dot(eAxis)) > 1 - 1e-6)) return null
    if (f.geomType === 'cylinder') {
      const off = new Vector(placement.origin).sub(center)
      if (off.sub(eAxis.mul(off.dot(eAxis))).length > near) return null
    }
  }

  const c = e.pointAt(0)
  const nPlane = fPlane.normalAt(c).normalized()
  const nCyl = fCyl.normalAt(c).normalized()
  const ax = nPlane
  const sweep = arcSweepInfo(e, center, ax)
  if (!sweep) return null

  const q = c.sub(center)
  const radial0 = q.sub(ax.mul(q.dot(ax))).normalized()
  const sRad = nCyl.dot(radial0)
  if (Math.abs(sRad) < 0.99) return null
  const isHole = sRad < 0
  const radialPerp = ax.cross(sweep.radialStart).normalized()

  const movesInward = (kind === 'convex' && !isHole) || (kind === 'concave' && isHole)
  if (movesInward && sPlane >= rEdge - 1e-3) return null

  const maxS = Math.max(sPlane, sCyl)
  const compactPad = Math.min(Math.max(maxS * 0.25, 0.25), 2.0)
  const widePad = Math.max(maxS * 0.6, 1.0)
  const pads = widePad > compactPad + 0.05 ? [compactPad, widePad] : [widePad]
  const seamAngles = sweep.isFullCircle ? [0.4, 0] : [0]

  const rawTools: Array<() => Part | null> = []
  const tools: Array<() => Part | null> = []
  for (const ang of seamAngles) {
    const radial =
      ang === 0
        ? sweep.radialStart
        : sweep.radialStart.mul(Math.cos(ang)).add(radialPerp.mul(Math.sin(ang))).normalized()
    const plane = new Plane(center, radial, radial.cross(ax))
    for (const pad of pads) {
      const makeRaw = (): Part | null => {
        try {
          let pts: [number, number, number][]
          if (kind === 'convex' && isHole) {
            const rInner = Math.max(1e-3, rEdge - Math.min(pad, rEdge * 0.5))
            const rOut = rEdge + sPlane
            // Extend bevel line slightly past both endpoints into open air so there are no coplanar face overlaps
            const dr = rOut - rEdge
            const dz = sCyl
            const ext = Math.min(0.25, Math.max(1e-3, (rEdge - rInner) / Math.max(dr, 1e-6) * 0.5))
            const pBot: [number, number, number] = [rEdge - dr * ext, -sCyl - dz * ext, 0]
            const pTop: [number, number, number] = [rOut + dr * ext, dz * ext, 0]
            pts = [
              pBot,
              pTop,
              [pTop[0], Math.max(pTop[1] + pad, pad), 0],
              [rInner, Math.max(pTop[1] + pad, pad), 0],
              [rInner, pBot[1], 0],
            ]
          } else if (kind === 'convex' && !isHole) {
            const rIn = rEdge - sPlane
            const rOut = rEdge + pad
            const dr = rEdge - rIn
            const dz = sCyl
            const ext = Math.min(0.25, Math.max(1e-3, (rIn - 1e-3) / Math.max(dr, 1e-6) * 0.5))
            const pTop: [number, number, number] = [rIn - dr * ext, dz * ext, 0]
            const pBot: [number, number, number] = [rEdge + dr * ext, -sCyl - dz * ext, 0]
            pts = [
              pBot,
              pTop,
              [pTop[0], Math.max(pTop[1] + pad, pad), 0],
              [Math.max(rOut, pBot[0] + pad), Math.max(pTop[1] + pad, pad), 0],
              [Math.max(rOut, pBot[0] + pad), pBot[1], 0],
            ]
          } else if (kind === 'concave' && !isHole) {
            const emb = Math.min(pad * 0.25, rEdge * 0.25, 0.25)
            const rIn = Math.max(1e-3, rEdge - emb)
            const rOut = rEdge + sPlane
            pts = [
              [rEdge, sCyl, 0],
              [rOut, 0, 0],
              [rOut, -emb, 0],
              [rIn, -emb, 0],
              [rIn, sCyl, 0],
            ]
          } else {
            const emb = Math.min(pad * 0.25, 0.25)
            const rIn = rEdge - sPlane
            const rOut = rEdge + emb
            pts = [
              [rEdge, sCyl, 0],
              [rIn, 0, 0],
              [rIn, -emb, 0],
              [rOut, -emb, 0],
              [rOut, sCyl, 0],
            ]
          }

          const edges2d = pts.map((p, idx) => Line(p, pts[(idx + 1) % pts.length]))
          const wire = ops.makeWireRaw(edges2d)
          return ops
            .makeSketchFromWires([wire], Plane.XY)
            .on(plane)
            .revolve(new Axis(center, sweep.revAxisDir), sweep.sweepDeg) as Part
        } catch (err) {
          if (!(err instanceof ModelingError) || _isCrash(err)) throw _crashOf(err)
          return null
        }
      }
      if (kind === 'concave') {
        rawTools.push(makeRaw)
        tools.push(() => trimConcaveByLedgeWalls(ops, makeRaw(), fs, sel))
      } else {
        tools.push(makeRaw)
      }
    }
  }

  const triArea = 0.5 * sPlane * sCyl
  const maxVol = Math.max(1e-7, sweep.sweepRad * (rEdge + sPlane) * triArea * 1.2)
  return {
    mode: kind === 'convex' ? 'cut' : 'fuse',
    tools,
    maxVol,
    rawFuseClip: kind === 'concave' ? { tools: rawTools, faces: fs } : undefined,
  }
}

function buildStraightEdgeChamfer(
  part: Part,
  ops: ForgeOps,
  edges: readonly Edge[],
  i: number,
  setback: number | Map<string, number>,
): ForgeChamferOp | null {
  const e = edges[i]
  const fs = [...e.faces()]
  if (!isStraightEdge(e) || fs.length !== 2 || !fs.every((f) => f.isPlanar)) return null
  const kind = e.convexity
  if (kind !== 'convex' && kind !== 'concave') return null

  const t = e.end.sub(e.start).normalized()
  const others = new Map(edges.filter((_, j) => j !== i).map((g) => [g._identity(), g]))
  const flaresBoth =
    kind === 'convex' &&
    edgeFlaresAlong(e, fs, e.start, t.neg()) &&
    edgeFlaresAlong(e, fs, e.end, t)
  const hasAnyShared = e.vertices().some((v) => v.edges().some((g) => others.has(g._identity())))
  for (const v of e.vertices()) {
    const shared = v.edges().filter((g) => others.has(g._identity()))
    const partnerFaceIds = new Set<number>()
    if (shared.length > 0) {
      const allCompatible = shared.every((g) => {
        if (isTangentChainPartner(e, g, v.point)) {
          for (const gf of g.faces()) partnerFaceIds.add(gf._f)
          return true
        }
        return (
          kind === 'convex' &&
          isStraightEdge(g) &&
          g.convexity === 'convex' &&
          [...g.faces()].every((f) => f.isPlanar)
        )
      })
      if (!allCompatible) return null
    }
    for (const f of v.faces()) {
      if (f._f === fs[0]._f || f._f === fs[1]._f || partnerFaceIds.has(f._f)) continue
      if (!f.isPlanar) return null
      if (Math.abs(Math.abs(f.normalAt(v.point).dot(t)) - 1) > 1e-4 && !flaresBoth && !hasAnyShared) return null
    }
  }

  let s0: number
  let s1: number
  if (typeof setback === 'number') {
    s0 = setback
    s1 = setback
  } else {
    const a = setback.get(fs[0]._identity())
    const b = setback.get(fs[1]._identity())
    if (a === undefined || b === undefined) return null
    s0 = a
    s1 = b
  }
  if (!(s0 > 1e-6 && s1 > 1e-6)) return null

  if (kind === 'convex') {
    return buildConvexPlanarChamfer(part, ops, e, fs, s0, s1, edges, i)
  }
  return buildConcavePlanarChamfer(ops, e, fs, s0, s1, edges)
}

/**
 * Apply Kernos Forge analytical chamfers to all eligible straight planar edges
 * in `sel` (optionally chamfering any remaining edges natively in equal mode).
 */
export function applyForgeChamfers(
  part: Part,
  ops: ForgeOps,
  sel: readonly Edge[],
  setbacks: readonly (number | Map<string, number>)[],
): Part | null {
  const forgeOps: ForgeChamferOp[] = []
  const claimed = new Set<number>()
  for (let i = 0; i < sel.length; i++) {
    const built =
      buildStraightEdgeChamfer(part, ops, sel, i, setbacks[i]) ??
      buildCircularEdgeChamfer(ops, sel[i], setbacks[i], sel)
    if (built !== null) {
      forgeOps.push(built)
      claimed.add(i)
    }
  }
  if (forgeOps.length === 0) return null

  const restIndices = sel.map((_, i) => i).filter((i) => !claimed.has(i))
  let cur: Part
  if (restIndices.length > 0) {
    const restSetbacks = restIndices.map((i) => setbacks[i])
    if (!restSetbacks.every((sb): sb is number => typeof sb === 'number' && Math.abs(sb - (restSetbacks[0] as number)) < 1e-9)) {
      return null
    }
    try {
      cur = part.chamfer(
        restIndices.map((i) => sel[i]),
        restSetbacks[0] as number,
        { propagate: false },
      )
    } catch {
      return null
    }
  } else {
    // Shapes are immutable values: reuse `part` directly so cached strict-validity
    // and mass properties survive across repeated preview frames without re-checking.
    cur = part
  }

  const previewFast = isForgePreviewMode()
  let inputStrict = previewFast ? false : cur.isValid({ strict: true })
  // Always apply concave `fuse` ops before convex `cut` ops so inner corner gussets
  // are fused before outer bevel cuts trim the exterior cleanly (e.g. shelled boxes).
  const orderedOps = [
    ...forgeOps.filter((op) => op.mode === 'fuse'),
    ...forgeOps.filter((op) => op.mode === 'cut'),
  ]
  for (const op of orderedOps) {
    const before = Number(cur._props(1e-6).volume)
    const beforeSolids = [...cur.solids()].length
    let after: Part | null = null
    let afterStrict = false
    let fallbackValid: Part | null = null
    // In preview mode `inputStrict` is false so the loop breaks immediately on the first valid tool;
    // keep fallback candidates available when op.tools[0] fails instead of aborting the preview.
    for (const makeTool of op.tools) {
      const tool = makeTool()
      if (!tool) continue
      try {
        const candidate = op.mode === 'cut' ? cur.cut(tool) : cur.fuse(tool)
        if (op.mode === 'cut' && [...candidate.faces()].length === 0) break
        if (!candidate.isValid()) continue
        if ([...candidate.solids()].length !== beforeSolids) continue
        const afterVol = Number(candidate._props(1e-6).volume)
        if (op.mode === 'cut' && !(afterVol > 1e-4)) continue
        const delta = op.mode === 'cut' ? before - afterVol : afterVol - before
        if (delta > 1e-7 && delta <= op.maxVol * 1.05 + 1e-4 * before) {
          if (!inputStrict) {
            after = candidate
            afterStrict = false
            break
          }
          // Single check(2) pass instead of isValid({ strict: true }) + check().
          const problems = candidate.check(2)
          const isStrict = problems.length === 0
          const isBenignOnly =
            !isStrict && problems.every((p) => /bInsideOut bit values don't match/i.test(p.message))
          if (isStrict || isBenignOnly) {
            after = candidate
            afterStrict = isStrict
            break
          }
          if (fallbackValid === null) {
            const hasBadLoop = problems.some((p) => /bad orientation|zero area/i.test(p.message))
            if (!hasBadLoop) fallbackValid = candidate
          }
        }
      } catch (err) {
        if (!(err instanceof ModelingError) || _isCrash(err)) throw _crashOf(err)
      }
    }
    if (after === null && fallbackValid !== null) {
      after = fallbackValid
      afterStrict = false
    }
    if (after === null && op.mode === 'fuse' && op.rawFuseClip) {
      for (const makeRaw of op.rawFuseClip.tools) {
        const raw = makeRaw()
        if (!raw) continue
        try {
          const fused = cur.fuse(raw)
          const candidate = trimConcaveByLedgeWalls(ops, fused, op.rawFuseClip.faces, sel)
          if (!candidate) continue
          if (!candidate.isValid()) continue
          if ([...candidate.solids()].length !== beforeSolids) continue
          const afterVol = Number(candidate._props(1e-6).volume)
          const delta = afterVol - before
          if (delta > 1e-7 && delta <= op.maxVol * 1.05 + 1e-4 * before) {
            if (!inputStrict) {
              after = candidate
              afterStrict = false
              break
            }
            const problems = candidate.check(2)
            const isStrict = problems.length === 0
            const isBenignOnly =
              !isStrict && problems.every((p) => /bInsideOut bit values don't match/i.test(p.message))
            if (isStrict || isBenignOnly) {
              after = candidate
              afterStrict = isStrict
              break
            }
            if (fallbackValid === null) {
              const hasBadLoop = problems.some((p) => /bad orientation|zero area/i.test(p.message))
              if (!hasBadLoop) fallbackValid = candidate
            }
          }
        } catch (err) {
          if (!(err instanceof ModelingError) || _isCrash(err)) throw _crashOf(err)
        }
      }
      if (after === null && fallbackValid !== null) {
        after = fallbackValid
        afterStrict = false
      }
    }
    if (after === null) return null
    cur = after
    inputStrict = afterStrict
  }
  markForgeUsed()
  return cur
}
