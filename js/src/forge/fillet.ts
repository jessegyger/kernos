// Kernos Forge — Rolling-ball solid fillet engine.
// Builds exact analytical rolling-ball spandrel solids and applies them via
// manifold Booleans (`cut` for convex edges, `fuse` for concave edges) when
// SMLib's native edge fillet solver cannot handle cliff rollovers, adjacent
// cylindrical faces, or overlapping setback heuristics.

import { ModelingError, _crashOf, _isCrash } from '../kernel.ts'
import { Axis, Plane, Vector, _radians } from '../geometry.ts'
import { Bezier, Line, Spline, ThreePointArc } from '../curves.ts'
import { loft } from '../operations.ts'
import type { Edge, Face, Part, Sketch, Wire } from '../shapes.ts'

export interface ForgeOps {
  copyPart(part: Part): Part
  makeWireRaw(edges: Edge[]): Wire
  makeSketchFromWires(wires: Wire[], plane: Plane): Sketch
}

interface ForgeFilletOp {
  mode: 'cut' | 'fuse' | 'intersect'
  tools: Array<() => Part | null>
  maxVol: number
  /** Optional minimum expected volume delta so degenerate sliver scratches are rejected. */
  minVol?: number
  /** Optional raw untrimmed tools + ledge faces for fuse-then-clip fallback when a pre-trimmed tool hits a coplanar face. */
  rawFuseClip?: { tools: Array<() => Part | null>; faces: readonly Face[] }
}

const TOUCH_FRACS = [0.01, 0.03, 0.07, 0.12, 0.2, 0.35, 0.5, 0.65, 0.8, 0.88, 0.93, 0.97, 0.99]

export function isStraightEdge(edge: Edge): boolean {
  if (edge.geomType === 'line') return true
  if (edge.geomType !== 'bspline') return false
  const chord = edge.start.distanceTo(edge.end)
  if (!(chord > 1e-5)) return false
  if (Math.abs(edge.length - chord) > 1e-4 * Math.max(1, chord)) return false
  const dir = edge.end.sub(edge.start).mul(1 / chord)
  for (const frac of [0.25, 0.5, 0.75]) {
    const rel = edge.pointAt(frac).sub(edge.start)
    const along = rel.dot(dir)
    const perp = rel.sub(dir.mul(along)).length
    if (perp > 1e-3) return false
  }
  return true
}

export function faceMaxSpanAlong(face: Face, c: Vector, dir: Vector): number {
  let maxProj = 0
  for (const g of face.edges()) {
    for (const pt of [g.start, g.center(), g.end]) {
      const proj = pt.sub(c).dot(dir)
      if (proj > maxProj) maxProj = proj
    }
  }
  return maxProj
}

function hasSideSupport(
  part: Part,
  face: Face,
  e: Edge,
  c: Vector,
  dir: Vector,
  normal: Vector,
  setback: number,
): boolean {
  return probeSide(part, e, dir.mul(setback), normal) || setback < faceMaxSpanAlong(face, c, dir) - 1e-4
}

function probeSide(
  part: Part,
  e: Edge,
  offset3: Vector,
  inwardNormal3: Vector,
  depth = 0.05,
): boolean {
  for (const frac of TOUCH_FRACS) {
    const pt = e.pointAt(frac).add(offset3).sub(inwardNormal3.mul(depth))
    try {
      if (part.classify(pt)[0] === 'inside') return true
    } catch {
      // try next sample along the edge
    }
  }
  return false
}

export function openAirEndMargin(
  part: Part,
  endPt: Vector,
  outDir: Vector,
  inwardPointRel: Vector,
  edgeLength: number,
): number {
  const maxMargin = Math.min(0.5, Math.max(0.05, 0.15 * edgeLength))
  try {
    const probeOuter = endPt.add(outDir.mul(0.05))
    const probeInner = endPt.add(inwardPointRel).add(outDir.mul(0.05))
    if (part.classify(probeOuter)[0] === 'outside' && part.classify(probeInner)[0] === 'outside') {
      return maxMargin
    }
  } catch {
    // conservative: do not extend if point classification fails
  }
  return 0
}

export type ForgeContinuity = 'G1' | 'G2' | 'G3' | null

function buildFilletBezierPoints(
  arcStart: [number, number, number],
  arcEnd: [number, number, number],
  cornerPt: [number, number, number],
  continuity: ForgeContinuity = null,
  fullness = 1.0,
): [number, number, number][] {
  const lerp = (a: [number, number, number], b: [number, number, number], f: number): [number, number, number] => [
    a[0] + (b[0] - a[0]) * f,
    a[1] + (b[1] - a[1]) * f,
    0,
  ]
  const w = Math.max(0.25, Math.min(1.65, Number.isFinite(fullness) ? fullness : 1.0))
  if (continuity === 'G3') {
    // Degree-7 Bezier with 4 collinear points on each leg -> exact G3 (kappa = 0, dkappa/ds = 0 at both ends).
    const f1 = Math.max(0.08, Math.min(0.45, 0.28 * w))
    const f2 = Math.max(0.16, Math.min(0.72, 0.56 * w))
    const f3 = Math.max(0.24, Math.min(0.94, 0.84 * w))
    return [
      arcStart,
      lerp(arcStart, cornerPt, f1),
      lerp(arcStart, cornerPt, f2),
      lerp(arcStart, cornerPt, f3),
      lerp(arcEnd, cornerPt, f3),
      lerp(arcEnd, cornerPt, f2),
      lerp(arcEnd, cornerPt, f1),
      arcEnd,
    ]
  }
  // G2 or Custom weight: degree-5 Bezier with 3 collinear points on each leg -> exact G2 (kappa = 0 at both ends).
  const f1 = Math.max(0.10, Math.min(0.55, 0.36 * w))
  const f2 = Math.max(0.20, Math.min(0.94, 0.74 * w))
  return [
    arcStart,
    lerp(arcStart, cornerPt, f1),
    lerp(arcStart, cornerPt, f2),
    lerp(arcEnd, cornerPt, f2),
    lerp(arcEnd, cornerPt, f1),
    arcEnd,
  ]
}

function splitBezierFirstHalf(
  pts: readonly [number, number, number][],
  t: number,
): [number, number, number][] {
  const left: [number, number, number][] = [pts[0]]
  let cur = pts.map((p) => [p[0], p[1], p[2]] as [number, number, number])
  while (cur.length > 1) {
    const next: [number, number, number][] = []
    for (let i = 0; i < cur.length - 1; i++) {
      next.push([
        cur[i][0] + (cur[i + 1][0] - cur[i][0]) * t,
        cur[i][1] + (cur[i + 1][1] - cur[i][1]) * t,
        cur[i][2] + (cur[i + 1][2] - cur[i][2]) * t,
      ])
    }
    left.push(next[0])
    cur = next
  }
  return left
}

function buildFilletProfileCurve(
  arcStart: [number, number, number],
  arcMid: [number, number, number],
  arcEnd: [number, number, number],
  cornerPt: [number, number, number],
  continuity: ForgeContinuity = null,
  fullness = 1.0,
): Edge {
  const isCustomWeight = Math.abs(fullness - 1.0) > 1e-3
  if (!continuity && !isCustomWeight) {
    return ThreePointArc(arcStart, arcMid, arcEnd)
  }
  if (continuity === 'G1' && !isCustomWeight) {
    return ThreePointArc(arcStart, arcMid, arcEnd)
  }
  return Bezier(buildFilletBezierPoints(arcStart, arcEnd, cornerPt, continuity, fullness))
}

function extrudeSection(
  ops: ForgeOps,
  plane: Plane,
  c: Vector,
  x: Vector,
  y: Vector,
  totalLen: number,
  arcStart: Vector,
  arcMid: Vector,
  arcEnd: Vector,
  backEnd: Vector,
  cornerPt: Vector,
  backStart: Vector,
  continuity: ForgeContinuity = null,
  fullness = 1.0,
  bezierCorner: Vector = c,
): Part | null {
  const loc = (p: Vector): [number, number, number] => [p.sub(c).dot(x), p.sub(c).dot(y), 0]
  try {
    const wire = ops.makeWireRaw([
      buildFilletProfileCurve(loc(arcStart), loc(arcMid), loc(arcEnd), loc(bezierCorner), continuity, fullness),
      Line(loc(arcEnd), loc(backEnd)),
      Line(loc(backEnd), loc(cornerPt)),
      Line(loc(cornerPt), loc(backStart)),
      Line(loc(backStart), loc(arcStart)),
    ])
    return ops.makeSketchFromWires([wire], Plane.XY).on(plane).extrude(totalLen) as Part
  } catch (err) {
    if (!(err instanceof ModelingError) || _isCrash(err)) throw _crashOf(err)
    return null
  }
}

/**
 * Find the closest parallel cliff edge (concave shelf or convex outer edge) on `face`
 * within `(1e-4, setback - 1e-4)` perpendicular distance along `inFaceDir` from straight edge `e`.
 */
export function findCliffEdge(
  face: Face,
  e: Edge,
  c: Vector,
  t: Vector,
  inFaceDir: Vector,
  setback: number,
): { h: number; convexity: 'concave' | 'convex' } | null {
  const eId = e._identity()
  const eVerts = new Set(e.vertices().map((v) => v._identity()))
  let best: { h: number; convexity: 'concave' | 'convex' } | null = null

  for (const g of face.edges()) {
    if (g._identity() === eId || g.geomType !== 'line') continue
    if (g.vertices().some((v) => eVerts.has(v._identity()))) continue
    if (g.convexity !== 'concave' && g.convexity !== 'convex') continue

    const gDir = g.end.sub(g.start)
    const gLen = gDir.length
    if (gLen <= 1e-4) continue
    if (Math.abs(gDir.normalized().dot(t)) < 0.999) continue

    const a = g.start.sub(c).dot(t)
    const b = g.end.sub(c).dot(t)
    const overlap = Math.min(Math.max(a, b), e.length) - Math.max(Math.min(a, b), 0)
    if (overlap <= 0.5 * e.length) continue

    const h = g.center().sub(c).dot(inFaceDir)
    if (h > 1e-4 && h <= setback + 1e-4) {
      if (best === null || h < best.h) {
        best = { h, convexity: g.convexity }
      }
    }
  }
  return best
}

function buildConvexCliffRollover(
  part: Part,
  ops: ForgeOps,
  e: Edge,
  fs: readonly Face[],
  radius: number,
): ForgeFilletOp | null {
  const c = e.start
  const t = e.end.sub(e.start).normalized()
  const n0 = fs[0].normalAt(c)
  const n1 = fs[1].normalAt(c)
  const theta = _radians(n0.angleTo(n1))
  if (!(theta > 1e-3 && theta < Math.PI - 1e-3)) return null

  const s = radius * Math.tan(theta / 2)
  const w0raw = n0.cross(t).normalized()
  const w0 = w0raw.dot(n1) > 0 ? w0raw.neg() : w0raw
  const w1raw = n1.cross(t).normalized()
  const w1 = w1raw.dot(n0) > 0 ? w1raw.neg() : w1raw

  let c0 = findCliffEdge(fs[0], e, c, t, w0, s)
  let c1 = findCliffEdge(fs[1], e, c, t, w1, s)
  if (c0?.convexity !== 'concave') c0 = null
  if (c1?.convexity !== 'concave') c1 = null

  if (c0 === null && c1 === null) return null

  // Pick the shorter face as the cliff side so wide asymmetric blocks can still
  // roll along the longer face even when both faces are shorter than the raw setback `s`.
  const shortIdx = c0 !== null && (c1 === null || c0.h <= c1.h) ? 0 : 1
  const cliff = (shortIdx === 0 ? c0 : c1)!
  const longCliff = shortIdx === 0 ? c1 : c0
  const h = cliff.h
  const nS = shortIdx === 0 ? n0 : n1
  const wS = shortIdx === 0 ? w0 : w1
  const nL = shortIdx === 0 ? n1 : n0
  const wL = shortIdx === 0 ? w1 : w0

  // Solve |(u * wL - nL * R) - (h * wS)|^2 = R^2 for tangency setback `u` along the long face.
  const D0 = wS.mul(-h).sub(nL.mul(radius))
  const b = D0.dot(wL)
  const q = D0.dot(D0) - radius * radius
  const disc = b * b - q
  if (disc < 0) return null
  const u = -b + Math.sqrt(disc)
  if (!(u > 1e-4)) return null
  if (longCliff !== null && !(u < longCliff.h - 1e-4)) return null

  const fL = shortIdx === 0 ? fs[1] : fs[0]
  if (!hasSideSupport(part, fL, e, c, wL, nL, u)) return null

  const pL = c.add(wL.mul(u))
  const pQ = c.add(wS.mul(h))
  const center = pL.sub(nL.mul(radius))
  const vP = pL.sub(center).normalized()
  const vQ = pQ.sub(center).normalized()
  const midDir = vP.add(vQ)
  if (midDir.length < 1e-6) return null
  const arcMid = center.add(midDir.normalized().mul(radius))

  const triArea = 0.5 * pL.sub(c).cross(pQ.sub(c)).length
  const dTheta = Math.acos(Math.max(-1, Math.min(1, vP.dot(vQ))))
  const segArea = 0.5 * radius * radius * (dTheta - Math.sin(dTheta))
  const maxVol = Math.max(1e-7, (triArea - segArea) * e.length)

  const outDir = nS.add(nL).normalized()
  const pad = Math.min(Math.max(radius * 0.25, 0.5), 5.0)
  const x = wL
  const y = t.cross(x)

  const spandrelRel = arcMid.sub(c).mul(0.5)
  const marginStart = openAirEndMargin(part, e.start, t.neg(), spandrelRel, e.length)
  const marginEnd = openAirEndMargin(part, e.end, t, spandrelRel, e.length)
  const totalLen = e.length + marginStart + marginEnd
  const plane = new Plane(c.sub(t.mul(marginStart)), x, t)

  const makeTool = (extDeg: number): Part | null => {
    let aP = pL
    let aQ = pQ
    if (extDeg > 0) {
      const ang = _radians(extDeg)
      aP = center.add(nL.mul(Math.cos(ang)).add(wL.mul(Math.sin(ang))).mul(radius))
      if (cliff.convexity === 'convex') {
        const vPperp = vP.sub(vQ.mul(vP.dot(vQ)))
        if (vPperp.length > 1e-6) {
          const tanQ = vPperp.normalized().neg()
          aQ = center.add(vQ.mul(Math.cos(ang)).add(tanQ.mul(Math.sin(ang))).mul(radius))
        }
      }
    }
    const bP = aP.add(nL.mul(pad))
    const bQ = aQ.add(outDir.mul(pad))
    const cOut = c.add(outDir.mul(pad))
    return extrudeSection(ops, plane, c, x, y, totalLen, aP, arcMid, aQ, bQ, cOut, bP)
  }

  const tools: Array<() => Part | null> = [() => makeTool(0), () => makeTool(0.5)]
  return { mode: 'cut', tools, maxVol }
}

export interface ConcaveMiterCut {
  vPt: Vector
  bisInPlane: Vector
  cutNormal: Vector
  extBack: number
  isStart: boolean
  /** When set, clips the cutter cleanly against a convex cylindrical wall instead of a flat plane. */
  cylinderClip?: { origin: Vector; axis: Vector; radius: number }
}

export function findConcaveMiterCuts(
  e: Edge,
  fs: readonly Face[],
  t: Vector,
  edges: readonly Edge[],
  i: number,
  extBack: number,
  filletRadius = 0,
): ConcaveMiterCut[] {
  const cuts: ConcaveMiterCut[] = []
  const eId = e._identity()
  const fIds = new Set(fs.map((f) => f._identity()))
  const others = edges.filter((_, j) => j !== i)
  const otherMap = new Map(others.map((g) => [g._identity(), g]))

  for (const v of e.vertices()) {
    const vPt = v.point
    const isStart = vPt.sub(e.start).length < vPt.sub(e.end).length
    const tOut = isStart ? t : t.neg()
    const vEdges = v.edges()
    const shared = vEdges.filter((g) => otherMap.has(g._identity()))

    if (shared.length === 1) {
      const eOther = shared[0]
      if (isStraightEdge(eOther) && eOther.convexity === 'convex') {
        const fOther = [...eOther.faces()]
        const sharedFace =
          fOther.length === 2 && fOther.every((f) => f.isPlanar)
            ? fOther.find((f) => fIds.has(f._identity()))
            : undefined
        const hasConcaveThird = vEdges.some(
          (g) => g._identity() !== eId && g._identity() !== eOther._identity() && g.convexity === 'concave',
        )
        if (sharedFace && hasConcaveThird) {
          const oeS = eOther.start
          const oeE = eOther.end
          const tOtherOut =
            oeS.sub(vPt).length < oeE.sub(vPt).length ? oeE.sub(oeS).normalized() : oeS.sub(oeE).normalized()
          const diff = tOut.sub(tOtherOut)
          const sum = tOut.add(tOtherOut)
          if (diff.length > 1e-6 && sum.length > 1e-6) {
            const nMiter = diff.normalized()
            const bisInPlane = sum.normalized()
            cuts.push({
              vPt,
              bisInPlane,
              cutNormal: nMiter.neg(),
              extBack,
              isStart,
            })
            continue
          }
        }
      }
    }

    // Single-edge termination at a concave V-notch / obstructing wall:
    // If `v` meets a concave edge whose non-shared planar face forms a wall facing `e`
    // (`tOut · nWall > 0`), clip the cutter tool against that wall plane so the cutter's
    // outward pad never punches a rectangular notch into the obstructing wall.
    for (const g of vEdges) {
      if (g._identity() === eId || g.convexity !== 'concave') continue
      const gFaces = [...g.faces()]
      if (gFaces.length !== 2) continue
      const sharesFace = gFaces.some((f) => fIds.has(f._identity()))
      if (!sharesFace) continue
      const wallFace = gFaces.find((f) => !fIds.has(f._identity()))
      if (!wallFace) continue
      let nWall: Vector
      try {
        nWall = wallFace.normalAt(vPt)
      } catch {
        continue
      }
      if (tOut.dot(nWall) <= 1e-3) continue
      if (wallFace.isPlanar) {
        const uRaw = tOut.cross(nWall)
        if (uRaw.length <= 1e-6) continue
        cuts.push({
          vPt,
          bisInPlane: uRaw.normalized(),
          cutNormal: nWall.neg(),
          extBack: 0,
          isStart,
        })
      } else if (wallFace.geomType === 'cylinder') {
        try {
          const sInfo = wallFace._surfaceInfo()
          const cylOrigin = new Vector(sInfo.placement.origin)
          const cylAxis = new Vector(sInfo.placement.z_dir).normalized()
          const cylRadius = Number(sInfo.radius)
          if (!(cylRadius > 1e-4)) continue
          const toPt = vPt.sub(cylOrigin)
          const radial = toPt.sub(cylAxis.mul(toPt.dot(cylAxis)))
          if (radial.length <= 1e-6 || nWall.dot(radial.normalized()) <= 0.5) continue
          const wallId = wallFace._identity()
          const cylRimSelected = others.some((og) => [...og.faces()].some((f) => f._identity() === wallId))
          if (cylRimSelected) {
            // The cylinder rim is also selected: extend the straight cutter into the cylinder's
            // bridge sector and miter it cleanly along the radial plane `cylCenter -> vPt` so it
            // never cuts into the cylinder's outer revolve, removes the pie-slice wedge at large
            // radii, and preserves a continuous flat top bridge at medium radii.
            const sideFace = fs.find((f) => Math.abs(f.normalAt(vPt).normalized().dot(cylAxis)) < 0.5)
            const radUnit = radial.normalized()
            const rawCutNormal = cylAxis.cross(radUnit)
            if (sideFace && rawCutNormal.length > 1e-6) {
              const nSide = sideFace.normalAt(vPt).normalized()
              const cutNormal = rawCutNormal.dot(nSide) >= 0 ? rawCutNormal.normalized() : rawCutNormal.normalized().neg()
              const distToCenter = Math.max(0, cylOrigin.sub(vPt).dot(tOut.neg()))
              cuts.push({
                vPt,
                bisInPlane: radUnit,
                cutNormal,
                extBack: distToCenter > 1e-3 ? distToCenter : Math.max(extBack, cylRadius),
                isStart,
              })
              // Preserve the cylinder's flat-top core (radius `cylRadius - filletRadius`) so
              // wide straight cutters never carve crescent notches into the cylinder's flat top.
              const coreRadius = cylRadius - filletRadius
              if (filletRadius > 1e-4 && coreRadius > 0.5) {
                cuts.push({
                  vPt,
                  bisInPlane: cylAxis,
                  cutNormal: nWall.neg(),
                  extBack: 0,
                  isStart,
                  cylinderClip: { origin: cylOrigin, axis: cylAxis, radius: coreRadius },
                })
              }
              continue
            }
          }
          // Convex cylindrical obstructing wall (rim not selected): trim the cutter cleanly
          // against the cylinder surface so the fillet terminates with a smooth curved intersection.
          cuts.push({
            vPt,
            bisInPlane: cylAxis,
            cutNormal: nWall.neg(),
            extBack: 0,
            isStart,
            cylinderClip: { origin: cylOrigin, axis: cylAxis, radius: cylRadius },
          })
        } catch {
          // Ignore if surface info unavailable
        }
      }
    }
  }
  return cuts
}

export function trimToolByMiterCuts(
  ops: ForgeOps,
  tool: Part | null,
  cuts: readonly ConcaveMiterCut[],
): Part | null {
  if (!tool || cuts.length === 0) return tool
  let cur = tool
  const bb = cur.bbox()
  const sz =
    Math.max(
      bb.max.x - bb.min.x,
      bb.max.y - bb.min.y,
      bb.max.z - bb.min.z,
      50,
    ) * 4
  const half = sz * 0.5
  for (const mc of cuts) {
    try {
      let clipper: Part
      if (mc.cylinderClip) {
        const { origin, axis, radius: r } = mc.cylinderClip
        const ref = Math.abs(axis.x) < 0.9 ? new Vector(1, 0, 0) : new Vector(0, 1, 0)
        const xDir = ref.sub(axis.mul(ref.dot(axis))).normalized()
        // Project vPt onto cylinder axis so the extruded cylinder reliably spans the cutter
        const axisMid = origin.add(axis.mul(mc.vPt.sub(origin).dot(axis)))
        const plane = new Plane(axisMid.sub(axis.mul(half)), xDir, axis)
        const wire = ops.makeWireRaw([
          ThreePointArc([r, 0, 0], [0, r, 0], [-r, 0, 0]),
          ThreePointArc([-r, 0, 0], [0, -r, 0], [r, 0, 0]),
        ])
        clipper = ops.makeSketchFromWires([wire], Plane.XY).on(plane).extrude(sz) as Part
      } else {
        const plane = new Plane(mc.vPt, mc.bisInPlane, mc.cutNormal)
        const wire = ops.makeWireRaw([
          Line([-half, -half, 0], [half, -half, 0]),
          Line([half, -half, 0], [half, half, 0]),
          Line([half, half, 0], [-half, half, 0]),
          Line([-half, half, 0], [-half, -half, 0]),
        ])
        clipper = ops.makeSketchFromWires([wire], Plane.XY).on(plane).extrude(sz) as Part
      }
      cur = cur.cut(clipper)
    } catch (err) {
      if (!(err instanceof ModelingError) || _isCrash(err)) throw _crashOf(err)
      return null
    }
  }
  markForgeUsed()
  return cur
}

export function edgeTangentAt(e: Edge, vPt: Vector): Vector | null {
  try {
    const atStart = e.start.sub(vPt).length <= e.end.sub(vPt).length
    return e.tangentAt(atStart ? 0 : 1).normalized()
  } catch {
    return null
  }
}

/**
 * True when `e` and `g` meet tangentially at `vPt` with the same convexity and share
 * at least one planar face (e.g. a straight edge running smoothly into a corner arc).
 */
export function isTangentChainPartner(e: Edge, g: Edge, vPt: Vector): boolean {
  if (e._identity() === g._identity()) return false
  if (e.convexity !== g.convexity) return false
  if (g.geomType !== 'line' && g.geomType !== 'circle') return false
  const eFaces = [...e.faces()]
  const gFaces = [...g.faces()]
  const sharesPlane = eFaces.some((ef) => ef.isPlanar && gFaces.some((gf) => gf._f === ef._f))
  if (!sharesPlane) return false
  const te = edgeTangentAt(e, vPt)
  const tg = edgeTangentAt(g, vPt)
  if (!te || !tg) return false
  return Math.abs(te.dot(tg)) > 0.998
}

export interface ArcSweepInfo {
  isFullCircle: boolean
  radialStart: Vector
  revAxisDir: Vector
  sweepRad: number
  sweepDeg: number
}

/**
 * Compute revolve start radial, axis direction, and sweep angle for either a full circle
 * or an open circular arc lying on a plane perpendicular to `ax`.
 */
export function arcSweepInfo(e: Edge, center: Vector, ax: Vector, rEdgeOverride?: number): ArcSweepInfo | null {
  const rEdge = rEdgeOverride ?? e.radius
  if (!(rEdge > 1e-4)) return null
  const isFullCircle = e.start.sub(e.end).length <= 1e-3
  const c0 = isFullCircle ? e.pointAt(0) : e.start
  const q0 = c0.sub(center)
  const q0p = q0.sub(ax.mul(q0.dot(ax)))
  if (!(q0p.length > 1e-6)) return null
  const radialStart = q0p.normalized()
  if (isFullCircle) {
    return {
      isFullCircle: true,
      radialStart,
      revAxisDir: ax,
      sweepRad: 2 * Math.PI,
      sweepDeg: 360,
    }
  }
  const sweepRad = e.length / rEdge
  if (!(sweepRad > 1e-4 && sweepRad < 2 * Math.PI - 1e-4)) return null
  const qEnd = e.end.sub(center)
  const qEndP = qEnd.sub(ax.mul(qEnd.dot(ax)))
  if (!(qEndP.length > 1e-6)) return null
  const radialEnd = qEndP.normalized()
  const qMid = e.pointAt(0.5).sub(center)
  const qMidP = qMid.sub(ax.mul(qMid.dot(ax)))
  if (!(qMidP.length > 1e-6)) return null
  const radialMid = qMidP.normalized()
  const half = sweepRad * 0.5
  const perp = ax.cross(radialStart)
  const midPlus = radialStart.mul(Math.cos(half)).add(perp.mul(Math.sin(half)))
  const midMinus = radialStart.mul(Math.cos(half)).sub(perp.mul(Math.sin(half)))
  // Always revolve positively around +ax (matching plane.yDir) by starting at whichever
  // endpoint sweeps counter-clockwise around +ax through radialMid.
  const ccwFromStart = midPlus.dot(radialMid) >= midMinus.dot(radialMid)
  return {
    isFullCircle: false,
    radialStart: ccwFromStart ? radialStart : radialEnd,
    revAxisDir: ax,
    sweepRad,
    sweepDeg: (sweepRad * 180) / Math.PI,
  }
}

/**
 * Clip an overflowing concave chamfer/fillet tool against any planar convex outer boundary
 * wall of the ledge face(s) so the added gusset terminates flush with the outer wall instead
 * of protruding into open air.
 */
export function trimConcaveByLedgeWalls(
  ops: ForgeOps,
  tool: Part | null,
  incidentFaces: readonly Face[],
  sel: readonly Edge[],
): Part | null {
  if (!tool) return null
  const selIds = new Set(sel.map((e) => e._identity()))
  const incidentIds = new Set(incidentFaces.map((f) => f._f))
  for (const se of sel) {
    for (const sf of se.faces()) incidentIds.add(sf._f)
  }
  const clipPlanes: Array<{ origin: Vector; normal: Vector }> = []
  const clipCylinders: Array<{ origin: Vector; axis: Vector; radius: number; keepInside: boolean }> = []
  const seenWallIds = new Set<number>()

  const otherPlanarNormals = incidentFaces
    .filter((f) => f.isPlanar)
    .map((f) => ({ id: f._f, n: f.normalAt().normalized() }))

  for (const f of incidentFaces) {
    if (!f.isPlanar) continue
    const fNorm = f.normalAt().normalized()
    for (const g of f.edges()) {
      if (selIds.has(g._identity())) continue
      if (g.convexity !== 'convex') continue
      for (const nb of g.faces()) {
        if (nb._f === f._f || incidentIds.has(nb._f) || seenWallIds.has(nb._f)) continue
        if (nb.isPlanar) {
          // Ignore degenerate zero-area sliver faces.
          if (!(nb.area > 1e-4)) continue
          const nbNorm = nb.normalAt().normalized()
          // Outer cliff wall roughly perpendicular to the ledge face.
          if (Math.abs(nbNorm.dot(fNorm)) > 0.25) continue
          // Never treat the underside/opposite side of another incident face as an outer cliff.
          if (otherPlanarNormals.some((o) => o.id !== f._f && nbNorm.dot(o.n) < -0.9)) continue
          const nbOrigin = nb.center()
          // A true convex half-space cliff wall of the ledge never slices across a selected edge
          // itself (which happens for re-entrant L-shaped/notched cutout walls on the ledge).
          const cutsSelectedEdge = sel.some(
            (se) =>
              se.start.sub(nbOrigin).dot(nbNorm) > 1e-2 ||
              se.end.sub(nbOrigin).dot(nbNorm) > 1e-2,
          )
          if (cutsSelectedEdge) continue
          seenWallIds.add(nb._f)
          clipPlanes.push({ origin: nbOrigin, normal: nbNorm })
        } else if (nb.geomType === 'cylinder') {
          try {
            const info = nb._surfaceInfo()
            const cylAxis = new Vector(info.placement.z_dir).normalized()
            const cylOrigin = new Vector(info.placement.origin)
            const cylR = nb.radius
            // Concave cylindrical wall (e.g. an upstream fillet) cutting across the planar ledge face:
            // cylinder axis is roughly parallel to the ledge face normal, and the face normal points
            // toward the cylinder axis (meaning open air is inside the cylinder).
            if (!(cylR > 1e-4) || Math.abs(cylAxis.dot(fNorm)) < 0.9) continue
            const pt = nb.interiorPoint()
            const rel = pt.sub(cylOrigin)
            const rad = rel.sub(cylAxis.mul(rel.dot(cylAxis)))
            if (rad.length < 1e-6) continue
            const dotRad = nb.normalAt(pt).dot(rad)
            if (Math.abs(dotRad) < 1e-6) continue
            const keepInside = dotRad > 0
            if (keepInside) {
              // Convex outer cylinder wall bounding the planar ledge (e.g. a boss/lip sitting on a
              // cylindrical post): only clip if all selected edges lie on/inside this cylinder.
              const distToAxis = (p: Vector): number => {
                const d = p.sub(cylOrigin)
                return d.sub(cylAxis.mul(d.dot(cylAxis))).length
              }
              const allInside = sel.every(
                (se) => distToAxis(se.start) <= cylR + 0.05 && distToAxis(se.end) <= cylR + 0.05,
              )
              if (!allInside) continue
            }
            seenWallIds.add(nb._f)
            clipCylinders.push({ origin: cylOrigin, axis: cylAxis, radius: cylR, keepInside })
          } catch {
            // ignore non-analytic / unreadable cylinder face
          }
        }
      }
    }
  }
  if (clipPlanes.length === 0 && clipCylinders.length === 0) return tool

  let cur = tool
  for (const cp of clipPlanes) {
    const bb = cur.bbox()
    let maxOut = -Infinity
    for (const px of [bb.min.x, bb.max.x]) {
      for (const py of [bb.min.y, bb.max.y]) {
        for (const pz of [bb.min.z, bb.max.z]) {
          const d = new Vector(px, py, pz).sub(cp.origin).dot(cp.normal)
          if (d > maxOut) maxOut = d
        }
      }
    }
    if (maxOut <= 1e-4) continue
    try {
      const sz =
        Math.max(bb.max.x - bb.min.x, bb.max.y - bb.min.y, bb.max.z - bb.min.z, 20) * 4
      const half = sz * 0.5
      const n = cp.normal
      const ref = Math.abs(n.x) < 0.9 ? new Vector(1, 0, 0) : new Vector(0, 1, 0)
      const u = n.cross(ref).normalized()
      const plane = new Plane(cp.origin, u, n)
      const wire = ops.makeWireRaw([
        Line([-half, -half, 0], [half, -half, 0]),
        Line([half, -half, 0], [half, half, 0]),
        Line([half, half, 0], [-half, half, 0]),
        Line([-half, half, 0], [-half, -half, 0]),
      ])
      const clipper = ops.makeSketchFromWires([wire], Plane.XY).on(plane).extrude(sz) as Part
      cur = cur.cut(clipper)
    } catch (err) {
      if (!(err instanceof ModelingError) || _isCrash(err)) throw _crashOf(err)
      return null
    }
  }
  for (const cc of clipCylinders) {
    try {
      const bb = cur.bbox()
      const sz =
        Math.max(bb.max.x - bb.min.x, bb.max.y - bb.min.y, bb.max.z - bb.min.z, cc.radius * 2, 20) * 4
      const mid = new Vector(
        0.5 * (bb.min.x + bb.max.x),
        0.5 * (bb.min.y + bb.max.y),
        0.5 * (bb.min.z + bb.max.z),
      )
      const proj = mid.sub(cc.origin).dot(cc.axis)
      const baseOrigin = cc.origin.add(cc.axis.mul(proj - sz * 0.5))
      const ref = Math.abs(cc.axis.x) < 0.9 ? new Vector(1, 0, 0) : new Vector(0, 1, 0)
      const u0 = cc.axis.cross(ref).normalized()
      const v0 = cc.axis.cross(u0).normalized()
      // Rotate the cylinder clipper seam slightly off the canonical X/Y axis so it never
      // collides with the host cylinder's seam during intersect/cut.
      const ang = 0.37
      const u = u0.mul(Math.cos(ang)).add(v0.mul(Math.sin(ang))).normalized()
      const plane = new Plane(baseOrigin, u, cc.axis)
      const r = cc.radius
      const wire = ops.makeWireRaw([
        ThreePointArc([r, 0, 0], [0, r, 0], [-r, 0, 0]),
        ThreePointArc([-r, 0, 0], [0, -r, 0], [r, 0, 0]),
      ])
      const clipper = ops.makeSketchFromWires([wire], Plane.XY).on(plane).extrude(sz) as Part
      cur = cc.keepInside ? cur.intersect(clipper) : cur.cut(clipper)
    } catch (err) {
      if (!(err instanceof ModelingError) || _isCrash(err)) throw _crashOf(err)
      return null
    }
  }
  markForgeUsed()
  return cur
}

function buildConvexPlanarFillet(
  part: Part,
  ops: ForgeOps,
  e: Edge,
  fs: readonly Face[],
  radius: number,
  edges: readonly Edge[],
  edgeIndex: number,
  continuity: ForgeContinuity = null,
  fullness = 1.0,
): ForgeFilletOp | null {
  const c = e.start
  const t = e.end.sub(e.start).normalized()
  const n0 = fs[0].normalAt(c)
  const n1 = fs[1].normalAt(c)
  const theta = _radians(n0.angleTo(n1))
  if (!(theta > 1e-3 && theta < Math.PI - 1e-3)) return null

  const s = Math.abs(theta - Math.PI / 2) < 1e-12 ? radius : radius * Math.tan(theta / 2)
  const w0raw = n0.cross(t).normalized()
  const w0 = w0raw.dot(n1) > 0 ? w0raw.neg() : w0raw
  const w1raw = n1.cross(t).normalized()
  const w1 = w1raw.dot(n0) > 0 ? w1raw.neg() : w1raw

  // Do not gouge into an adjacent parallel concave shelf inside either setback.
  const c0 = findCliffEdge(fs[0], e, c, t, w0, s)
  const c1 = findCliffEdge(fs[1], e, c, t, w1, s)
  if ((c0 !== null && c0.convexity === 'concave') || (c1 !== null && c1.convexity === 'concave')) {
    return null
  }

  const p0 = c.add(w0.mul(s))
  const p1 = c.add(w1.mul(s))
  const center = p0.sub(n0.mul(radius))
  const midDir = n0.add(n1).normalized()
  const arcMid = center.add(midDir.mul(radius))
  const x = w0
  const y = t.cross(x)

  // Fast full-devour early-out: if every bbox corner lies strictly outside the
  // rolling-ball wedge, cutting would devour the entire solid without running C++ Booleans.
  const bb = part.bbox()
  const xs = [bb.min.x, bb.max.x]
  const ys = [bb.min.y, bb.max.y]
  const zs = [bb.min.z, bb.max.z]
  let allInWedge = true
  let minU = Infinity
  let maxU = -Infinity
  let minV = Infinity
  let maxV = -Infinity
  let minT = Infinity
  let maxT = -Infinity
  for (const px of xs) {
    for (const py of ys) {
      for (const pz of zs) {
        const corner = new Vector(px, py, pz)
        const rel = corner.sub(c)
        const projT = rel.dot(t)
        if (projT < minT) minT = projT
        if (projT > maxT) maxT = projT
        if (allInWedge) {
          if (
            rel.dot(n0) > 1e-4 ||
            rel.dot(n1) > 1e-4 ||
            corner.sub(p0).dot(w0) > 1e-4 ||
            corner.sub(p1).dot(w1) > 1e-4
          ) {
            allInWedge = false
          } else {
            const u = rel.dot(x)
            const v = rel.dot(y)
            if (u < minU) minU = u
            if (u > maxU) maxU = u
            if (v < minV) minV = v
            if (v > maxV) maxV = v
          }
        }
      }
    }
  }
  if (allInWedge) {
    const cu = center.sub(c).dot(x)
    const cv = center.sub(c).dot(y)
    const clampU = Math.max(minU, Math.min(cu, maxU))
    const clampV = Math.max(minV, Math.min(cv, maxV))
    if (Math.hypot(cu - clampU, cv - clampV) >= radius - 1e-4) {
      return null
    }
  }

  const inwardBisector = w0.add(w1).normalized().mul(Math.min(s * 0.25, 0.2))
  const eId = e._identity()
  const faceIds = new Set(fs.map((f) => f._identity()))

  // Check whether an end vertex terminates on a planar bounding cap face `fCap` that bounds both
  // incident faces `fs[0]` and `fs[1]` while the solid itself continues past `fCap` (e.g. a block
  // sitting on top of a cylinder at z = 54.4). In that case we must NEVER extend past `fCap` by an
  // open-air margin, because the rolling ball's wide reach would gouge into the geometry beyond it.
  const hasSolidBeyondBoundingCap = (endPt: Vector, outT: Vector): boolean => {
    for (const v of e.vertices()) {
      if (v.point.sub(endPt).length > 1e-3) continue
      for (const fCap of v.faces()) {
        if (faceIds.has(fCap._identity()) || !fCap.isPlanar) continue
        let nCap: Vector
        try {
          nCap = fCap.normalAt(endPt).normalized()
        } catch {
          continue
        }
        if (nCap.dot(outT) <= 0.95) continue
        // Confirm both incident faces lie on the kept side of `fCap` (`<= 1e-2`).
        let boundsBoth = true
        for (const f of fs) {
          for (const g of f.edges()) {
            if (
              g.start.sub(endPt).dot(nCap) > 1e-2 ||
              g.end.sub(endPt).dot(nCap) > 1e-2
            ) {
              boundsBoth = false
              break
            }
          }
          if (!boundsBoth) break
        }
        if (!boundsBoth) continue
        // Check if `part`'s bounding box extends strictly past `fCap` on the `+nCap` side.
        for (const px of xs) {
          for (const py of ys) {
            for (const pz of zs) {
              if (new Vector(px, py, pz).sub(endPt).dot(nCap) > 1e-2) {
                return true
              }
            }
          }
        }
      }
    }
    return false
  }

  const capBlockedStart = hasSolidBeyondBoundingCap(e.start, t.neg())
  const capBlockedEnd = hasSolidBeyondBoundingCap(e.end, t)
  let marginStart = capBlockedStart ? 0 : openAirEndMargin(part, e.start, t.neg(), inwardBisector, e.length)
  let marginEnd = capBlockedEnd ? 0 : openAirEndMargin(part, e.end, t, inwardBisector, e.length)

  // On polygonal/flaring tops (e.g. hexagon, octagon, trapezoid), adjacent faces flare outward
  // past e.start / e.end along ±t. Extend the rolling-ball tool across the flaring span so it
  // sweeps cleanly across the whole top instead of cutting a narrow notch with cliff walls.
  const flaresAlong = (endPt: Vector, outT: Vector): boolean => {
    let hasFlare = false
    for (const v of e.vertices()) {
      if (v.point.sub(endPt).length > 1e-3) continue
      for (const g of v.edges()) {
        if (g._identity() === eId) continue
        if (g.convexity === 'concave') return false
        if (![...g.faces()].some((f) => faceIds.has(f._identity()))) continue
        const otherPt = g.start.sub(endPt).length > g.end.sub(endPt).length ? g.start : g.end
        if (otherPt.sub(endPt).dot(outT) > 1e-3) hasFlare = true
      }
    }
    return hasFlare
  }
  if (!capBlockedStart && flaresAlong(e.start, t.neg())) {
    marginStart = Math.max(marginStart, Math.max(0, -minT) + 0.5)
  }
  if (!capBlockedEnd && flaresAlong(e.end, t)) {
    marginEnd = Math.max(marginEnd, Math.max(0, maxT - e.length) + 0.5)
  }

  const miterCuts = findConcaveMiterCuts(e, fs, t, edges, edgeIndex, Math.max(radius * 3, 20), radius)
  for (const mc of miterCuts) {
    if (mc.isStart) {
      marginStart = Math.max(marginStart, mc.extBack)
    } else {
      marginEnd = Math.max(marginEnd, mc.extBack)
    }
  }

  const totalLen = e.length + marginStart + marginEnd
  const plane = new Plane(c.sub(t.mul(marginStart)), x, t)

  const compactPad = Math.min(Math.max(radius * 0.25, 0.5), 5.0)
  const widePad = Math.max(radius * 1.5, s * 1.5)

  // Check if the solid extends past `F0` (+n0) or `F1` (+n1) beyond `compactPad` (e.g. a wider
  // base cylinder or flange below a sloped block). If the `compactPad` back wall would slice
  // through solid material, expand that side's pad outward until it exits into open air so the
  // fillet cuts cleanly behind the arc instead of leaving a thin slot/wafer fin.
  let maxOut0 = 0
  let maxOut1 = 0
  for (const px of xs) {
    for (const py of ys) {
      for (const pz of zs) {
        const rel = new Vector(px, py, pz).sub(c)
        const d0 = rel.dot(n0)
        const d1 = rel.dot(n1)
        if (d0 > maxOut0) maxOut0 = d0
        if (d1 > maxOut1) maxOut1 = d1
      }
    }
  }

  const cosTheta = n0.dot(n1)
  const sin2Theta = Math.max(1e-6, 1 - cosTheta * cosTheta)
  const computeCornerOut = (baseC: Vector, p0Pad: number, p1Pad: number): Vector => {
    const eff0 = Math.max(p0Pad, p1Pad * Math.max(0, cosTheta))
    const eff1 = Math.max(p1Pad, p0Pad * Math.max(0, cosTheta))
    const alpha = (eff0 - eff1 * cosTheta) / sin2Theta
    const beta = (eff1 - eff0 * cosTheta) / sin2Theta
    return baseC.add(n0.mul(alpha)).add(n1.mul(beta))
  }

  let pad0 = compactPad
  let pad1 = compactPad
  if (maxOut0 > compactPad - 1e-3 || maxOut1 > compactPad - 1e-3) {
    const span0 = maxOut0 > compactPad - 1e-3 ? faceMaxSpanAlong(fs[0], c, w0) : Infinity
    const span1 = maxOut1 > compactPad - 1e-3 ? faceMaxSpanAlong(fs[1], c, w1) : Infinity
    const overflows0 = maxOut0 > compactPad - 1e-3 && s > span0 + 1e-3
    const overflows1 = maxOut1 > compactPad - 1e-3 && s > span1 + 1e-3
    if (overflows0 || overflows1) {
      const tFracs = [0.1, 0.3, 0.5, 0.7, 0.9]
      const isSolidAt = (pt: Vector): boolean => {
        try {
          return part.classify(pt)[0] !== 'outside'
        } catch {
          return false
        }
      }
      // Only treat a back-wall hit as a continuous solid protrusion (like a wider lower flange
      // attached directly behind an overflowed face) when `s` overflows past that face's span AND
      // there is NO open air gap between `aSide` and `aSide + nSide * compactPad` along `e`.
      const hasContinuousProtrusion = (side: 0 | 1): boolean => {
        const aSide = side === 0 ? p0 : p1
        const nSide = side === 0 ? n0 : n1
        const probeNear = Math.min(0.5, compactPad * 0.25)
        const probeMid = compactPad * 0.5
        for (const tf of tFracs) {
          const basePt = aSide.add(t.mul(tf * e.length))
          if (
            isSolidAt(basePt.add(nSide.mul(probeNear))) &&
            isSolidAt(basePt.add(nSide.mul(probeMid))) &&
            isSolidAt(basePt.add(nSide.mul(compactPad)))
          ) {
            return true
          }
        }
        return false
      }
      const backWallHitsSolid = (side: 0 | 1, testPad: number): boolean => {
        const aSide = side === 0 ? p0 : p1
        const nSide = side === 0 ? n0 : n1
        for (const tf of tFracs) {
          const probe = aSide.add(t.mul(tf * e.length)).add(nSide.mul(testPad))
          if (isSolidAt(probe)) return true
        }
        return false
      }
      if (overflows0 && hasContinuousProtrusion(0)) {
        const limit0 = maxOut0 + 1.0
        const step0 = Math.max(2.0, (limit0 - compactPad) / 8)
        while (pad0 < limit0 && backWallHitsSolid(0, pad0)) {
          pad0 = Math.min(limit0, pad0 + step0)
        }
        if (pad0 < limit0) pad0 = Math.min(limit0, pad0 + 1.0)
      }
      if (overflows1 && hasContinuousProtrusion(1)) {
        const limit1 = maxOut1 + 1.0
        const step1 = Math.max(2.0, (limit1 - compactPad) / 8)
        while (pad1 < limit1 && backWallHitsSolid(1, pad1)) {
          pad1 = Math.min(limit1, pad1 + step1)
        }
        if (pad1 < limit1) pad1 = Math.min(limit1, pad1 + 1.0)
      }
    }
  }
  const expandedBack = pad0 > compactPad + 1e-3 || pad1 > compactPad + 1e-3

  const makeTool = (p0Pad: number, p1Pad: number, shiftMid: number, extDeg: number): Part | null => {
    const shift = shiftMid !== 0 ? midDir.mul(shiftMid) : null
    const cUse = shift ? center.add(shift) : center
    const midUse = shift ? arcMid.add(shift) : arcMid
    let a0 = shift ? p0.add(shift) : p0
    let a1 = shift ? p1.add(shift) : p1
    if (extDeg > 0) {
      const ang = _radians(extDeg)
      const ca = Math.cos(ang)
      const sa = Math.sin(ang)
      a0 = cUse.add(n0.mul(ca).add(w0.mul(sa)).mul(radius))
      a1 = cUse.add(n1.mul(ca).add(w1.mul(sa)).mul(radius))
    }
    const b0 = a0.add(n0.mul(p0Pad))
    const b1 = a1.add(n1.mul(p1Pad))
    const cornerOut =
      Math.abs(p0Pad - p1Pad) < 1e-6
        ? c.add(midDir.mul(p0Pad * 2))
        : computeCornerOut(c, p0Pad, p1Pad)
    const raw = extrudeSection(
      ops,
      plane,
      c,
      x,
      y,
      totalLen,
      a0,
      midUse,
      a1,
      b1,
      cornerOut,
      b0,
      continuity,
      fullness,
    )
    return trimToolByMiterCuts(ops, raw, miterCuts)
  }

  const tools: Array<() => Part | null> = [
    () => makeTool(pad0, pad1, 0, 0),
    () => makeTool(pad0, pad1, 1e-4, 0),
    () => makeTool(pad0, pad1, -1e-4, 0),
    () => makeTool(pad0, pad1, 1e-3, 0)?.toNurbs() ?? null,
    () => makeTool(pad0, pad1, -1e-3, 0)?.toNurbs() ?? null,
    () => makeTool(pad0, pad1, 0, 2),
  ]
  const wide0 = Math.max(widePad, pad0)
  const wide1 = Math.max(widePad, pad1)
  if (wide0 > pad0 + 0.1 || wide1 > pad1 + 0.1) {
    tools.push(
      () => makeTool(wide0, wide1, 0, 0),
      () => makeTool(wide0, wide1, 1e-4, 0),
      () => makeTool(wide0, wide1, 1e-3, 0)?.toNurbs() ?? null,
      () => makeTool(wide0, wide1, 0, 2),
    )
  }

  const spandrelArea = radius * radius * (Math.tan(theta / 2) - theta / 2)
  const extraBackArea = expandedBack ? pad0 * s + pad1 * s + pad0 * pad1 : 0
  const volSpan = Math.max(e.length, Math.min(totalLen, maxT - minT))
  // Reject degenerate sub-1% surface scratches (e.g. from `extDeg = 2` grazing a pocket face)
  // while still allowing partial-length fillets on edges trimmed by earlier adjacent fillets.
  const minVol = Math.max(1e-7, spandrelArea * Math.min(e.length, radius) * 0.01)
  return { mode: 'cut', tools, maxVol: (spandrelArea + extraBackArea) * volSpan, minVol }
}

function localConcaveSpanAlong(
  part: Part,
  e: Edge,
  f: Face,
  c: Vector,
  n: Vector,
  w: Vector,
  s: number,
): number {
  const globalSpan = faceMaxSpanAlong(f, c, w)
  if (globalSpan <= s) return globalSpan
  const probeEps = Math.min(0.02, s * 0.02)
  const fracs = [0.25, 0.5, 0.75]
  const insideAt = (frac: number, dist: number): boolean => {
    try {
      return part.classify(e.pointAt(frac).add(w.mul(dist)).sub(n.mul(probeEps)))[0] !== 'outside'
    } catch {
      return true
    }
  }
  // Clamp only when the wall across the edge interior is uniformly shorter than `s` (e.g. a
  // U-shaped or notched face whose distant arms rise above `s` while the ledge along `e` is
  // flat and shorter than `s`). Sharply tapered walls (minLocal < 0.5 * maxLocal, e.g. a
  // fillet running into a curved cylinder slope) stay unclamped and rely on
  // `trimConcaveByLedgeWalls` to clip the taper flush at full radius.
  for (const frac of fracs) {
    if (insideAt(frac, s)) return globalSpan
  }
  let minLocal = Infinity
  let maxLocal = 0
  for (const frac of fracs) {
    if (!insideAt(frac, probeEps)) continue
    let lo = probeEps
    let hi = s
    for (let iter = 0; iter < 14; iter += 1) {
      const mid = 0.5 * (lo + hi)
      if (insideAt(frac, mid)) lo = mid
      else hi = mid
    }
    if (lo < minLocal) minLocal = lo
    if (lo > maxLocal) maxLocal = lo
  }
  if (!(maxLocal > 1e-4) || minLocal < 0.5 * maxLocal) return globalSpan
  return minLocal
}

function buildConcavePlanarFillet(
  part: Part,
  ops: ForgeOps,
  e: Edge,
  fs: readonly Face[],
  radius: number,
  edges: readonly Edge[],
  continuity: ForgeContinuity = null,
  fullness = 1.0,
  edgeIdx = 0,
): ForgeFilletOp | null {
  const c = e.start
  const t = e.end.sub(e.start).normalized()
  const n0 = fs[0].normalAt(c)
  const n1 = fs[1].normalAt(c)
  const theta = _radians(n0.angleTo(n1))
  if (!(theta > 1e-3 && theta < Math.PI - 1e-3)) return null

  const s = radius * Math.tan(theta / 2)
  // On a concave corner each face extends *into* the other face's outward half-space.
  const w0raw = n0.cross(t).normalized()
  const w0 = w0raw.dot(n1) < 0 ? w0raw.neg() : w0raw
  const w1raw = n1.cross(t).normalized()
  const w1 = w1raw.dot(n0) < 0 ? w1raw.neg() : w1raw

  const L0 = localConcaveSpanAlong(part, e, fs[0], c, n0, w0, s)
  const L1 = localConcaveSpanAlong(part, e, fs[1], c, n1, w1, s)
  if (!(L0 > 1e-4 && L1 > 1e-4)) return null

  // Do not gouge into an adjacent parallel concave shelf inside either clamped setback.
  const c0 = findCliffEdge(fs[0], e, c, t, w0, Math.min(s, L0))
  const c1 = findCliffEdge(fs[1], e, c, t, w1, Math.min(s, L1))
  if ((c0 !== null && c0.convexity === 'concave') || (c1 !== null && c1.convexity === 'concave')) {
    return null
  }

  let p0: Vector
  let p1: Vector
  let arcMid: Vector | null = null
  const isPhase1 = s < L0 - 1e-4 && s < L1 - 1e-4

  if (isPhase1) {
    // Phase 1: standard tangent concave fillet strictly inside both adjacent faces.
    p0 = c.add(w0.mul(s))
    p1 = c.add(w1.mul(s))
    const center = p0.add(n0.mul(radius))
    const midDir = n0.add(n1).neg().normalized()
    arcMid = center.add(midDir.mul(radius))
  } else {
    // Phase 2 & 3: a concave fillet never extends past either face's tip into open air.
    // Once it reaches the shorter face's tip, pin that end to the tip while staying
    // tangent to the longer face (Phase 2); once it reaches both tips, pin both ends
    // and flatten the circular arc smoothly toward the chord T0-T1 as R grows (Phase 3).
    const T0 = c.add(w0.mul(L0))
    const T1 = c.add(w1.mul(L1))
    let solvedPhase2 = false

    const tryPin = (
      tPin: Vector,
      wLong: Vector,
      nLong: Vector,
      lLong: number,
      pinIs0: boolean,
    ): boolean => {
      const rel = tPin.sub(c)
      const h = rel.dot(nLong)
      const a = rel.dot(wLong)
      if (!(h > 1e-6) || 2 * radius <= h + 1e-6) return false
      const u = a + Math.sqrt(h * (2 * radius - h))
      if (!(u > 1e-4 && u < lLong - 1e-4)) return false
      const pLong = c.add(wLong.mul(u))
      const center = pLong.add(nLong.mul(radius))
      const d0 = tPin.sub(center).normalized()
      const d1 = pLong.sub(center).normalized()
      const sum = d0.add(d1)
      if (sum.length <= 1e-6) return false
      p0 = pinIs0 ? tPin : pLong
      p1 = pinIs0 ? pLong : tPin
      arcMid = center.add(sum.normalized().mul(radius))
      return true
    }

    if (L0 <= L1) {
      solvedPhase2 = tryPin(T0, w1, n1, L1, true)
    } else {
      solvedPhase2 = tryPin(T1, w0, n0, L0, false)
    }

    if (!solvedPhase2) {
      // Phase 3: both ends pinned at T0 and T1.
      p0 = T0
      p1 = T1
      const chord = T1.sub(T0)
      const d = chord.length
      if (!(d > 1e-4) || 2 * radius <= d + 1e-6) return null
      const midPt = T0.add(T1).mul(0.5)
      const chordUnit = chord.mul(1 / d)
      const airRaw = n0.add(n1)
      const airPerp = airRaw.sub(chordUnit.mul(airRaw.dot(chordUnit)))
      if (airPerp.length <= 1e-6) return null
      const chordAir = airPerp.normalized()
      const dist = Math.sqrt(Math.max(0, radius * radius - (d * 0.5) * (d * 0.5)))
      const sag = radius - dist
      arcMid = sag > 1e-3 ? midPt.sub(chordAir.mul(sag)) : null
    }
  }

  const isNonCircular =
    (continuity !== null && continuity !== 'G1') || Math.abs(fullness - 1.0) > 1e-3
  const baseEps = Math.min(0.05, Math.min(L0, L1) * 0.05, radius * 0.05)
  const eps = isNonCircular && edges.length > 1 ? baseEps * (1 + (edgeIdx % 5) * 0.13) : baseEps
  const b0 = p0!.sub(n0.mul(eps)).sub(w0.mul(eps))
  const b1 = p1!.sub(n1.mul(eps)).sub(w1.mul(eps))
  const cIn = c.sub(n0.mul(eps)).sub(n1.mul(eps))

  // Mitered extensions at convex boss/tab corners where another selected straight concave
  // edge meets `e` on a shared planar base face: extend `e` past the corner vertex by the
  // partner's base-face setback and cut along the exact diagonal miter plane so both fillets
  // meet cleanly at the same height without protruding above a shorter ledge.
  // At concave inside-pocket corners where `e` terminates against a solid perpendicular wall
  // (outward normal pointing back along the edge), embed the end by `eps` into that solid wall
  // so end caps never sit coplanar with the pocket wall during Boolean fuse.
  const miterCuts: ConcaveMiterCut[] = []
  let extStart = 0
  let extEnd = 0
  const eId = e._identity()
  const fsIds = new Set(fs.map((f) => f._f))
  for (const isStart of [true, false]) {
    const vPt = isStart ? e.start : e.end
    let hasConvexMiter = false
    for (const g of edges) {
      if (g._identity() === eId) continue
      if (g.geomType !== 'line' || g.convexity !== 'concave') continue
      if (g.start.sub(vPt).length >= 1e-3 && g.end.sub(vPt).length >= 1e-3) continue
      if (!isConvexCornerConcavePair(e, g, vPt)) continue
      const fsG = [...g.faces()]
      const fBase = fs.find((fa) => fsG.some((fb) => fb._f === fa._f))
      if (!fBase) continue
      const fWallE = fs.find((f) => f._f !== fBase._f)!
      const fWallG = fsG.find((f) => f._f !== fBase._f)!
      const nBase = fBase.normalAt(vPt).normalized()
      const wE = fWallE.normalAt(vPt).normalized()
      const wG = fWallG.normalAt(vPt).normalized()
      const baseIs0 = fBase._f === fs[0]._f
      const lE = Math.min(s, baseIs0 ? L0 : L1)
      const lG = Math.min(s, localConcaveSpanAlong(part, g, fBase, g.start, nBase, wG, s))
      if (!(lE > 1e-4 && lG > 1e-4)) continue
      const diag = wE.mul(lE).add(wG.mul(lG))
      const cutRaw = wG.mul(lE).sub(wE.mul(lG))
      if (diag.length < 1e-6 || cutRaw.length < 1e-6) continue
      const extBack = lG + 0.05
      miterCuts.push({
        vPt,
        bisInPlane: diag.normalized(),
        cutNormal: cutRaw.normalized(),
        extBack,
        isStart,
      })
      hasConvexMiter = true
      if (isStart) extStart = Math.max(extStart, extBack)
      else extEnd = Math.max(extEnd, extBack)
    }
    if (!hasConvexMiter) {
      const outDir = isStart ? t.neg() : t
      const vObj = e.vertices().find((v) => v.point.distanceTo(vPt) < 1e-3)
      if (vObj) {
        let hitsSolidWall = false
        for (const ve of vObj.edges()) {
          for (const vf of ve.faces()) {
            if (fsIds.has(vf._f) || !vf.isPlanar) continue
            try {
              if (vf.normalAt(vPt).normalized().dot(outDir) < -0.5) {
                hitsSolidWall = true
                break
              }
            } catch {
              // ignore unreadable face normal
            }
          }
          if (hitsSolidWall) break
        }
        if (hitsSolidWall) {
          if (isStart) extStart = Math.max(extStart, eps)
          else extEnd = Math.max(extEnd, eps)
        }
      }
    }
  }

  const x = w0
  const y = t.cross(x)
  const totalLen = e.length + extStart + extEnd
  const plane = new Plane(c.sub(t.mul(extStart)), x, t)
  const triArea = 0.5 * p0!.sub(c).cross(p1!.sub(c)).length
  const isCustomProfile =
    isPhase1 &&
    ((continuity !== null && continuity !== 'G1') || Math.abs(fullness - 1.0) > 1e-3)
  const buildRawTool = (bo0: Vector, bo1: Vector, sink = 0): Part | null => {
    if (arcMid !== null) {
      if (sink > 0) {
        const shift = n0.mul(-sink).sub(n1.mul(sink))
        const p0S = p0!.add(shift)
        const p1S = p1!.add(shift)
        const midS = arcMid.add(shift)
        const cS = c.add(shift)
        const bo0S = bo0.add(shift)
        const bo1S = bo1.add(shift)
        return extrudeSection(
          ops,
          plane,
          c,
          x,
          y,
          totalLen,
          p0S,
          midS,
          p1S,
          bo1S,
          cIn,
          bo0S,
          isPhase1 ? continuity : null,
          isPhase1 ? fullness : 1.0,
          cS,
        )
      }
      return extrudeSection(
        ops,
        plane,
        c,
        x,
        y,
        totalLen,
        p0!,
        arcMid,
        p1!,
        bo1,
        cIn,
        bo0,
        isPhase1 ? continuity : null,
        isPhase1 ? fullness : 1.0,
      )
    }
    const loc = (p: Vector): [number, number, number] => [p.sub(c).dot(x), p.sub(c).dot(y), 0]
    try {
      const wire = ops.makeWireRaw([
        Line(loc(p0!), loc(p1!)),
        Line(loc(p1!), loc(bo1)),
        Line(loc(bo1), loc(cIn)),
        Line(loc(cIn), loc(bo0)),
        Line(loc(bo0), loc(p0!)),
      ])
      return ops.makeSketchFromWires([wire], Plane.XY).on(plane).extrude(totalLen) as Part
    } catch (err) {
      if (!(err instanceof ModelingError) || _isCrash(err)) throw _crashOf(err)
      return null
    }
  }
  const makeTool = (): Part | null => {
    const mitered = trimToolByMiterCuts(ops, buildRawTool(b0, b1), miterCuts)
    return trimConcaveByLedgeWalls(ops, mitered, fs, edges)
  }
  const b0Perp = p0!.sub(n0.mul(eps))
  const b1Perp = p1!.sub(n1.mul(eps))
  const makePerpTool = (): Part | null => {
    const mitered = trimToolByMiterCuts(ops, buildRawTool(b0Perp, b1Perp), miterCuts)
    return trimConcaveByLedgeWalls(ops, mitered, fs, edges)
  }
  const tools: Array<() => Part | null> = [makeTool, makePerpTool]
  if (isCustomProfile && arcMid !== null) {
    // G2/G3/Custom Bezier curves approach p0/p1 with zero curvature (flat tangent leg), which
    // creates a near-coplanar grazing ribbon against the planar walls during SMLib Boolean fuse.
    // Sinking the Bezier profile by 2 microns into both walls forces a crisp transverse SSI curve
    // with zero sliver/gap warnings while keeping the visible blend geometry identical.
    // Slightly perturbing sink per edge in multi-edge concave selections avoids symmetric
    // diagonal Bezier self-tangency where two identical inside-pocket fillets cross at 90°.
    const baseSink = Math.min(2e-3, baseEps * 0.25)
    const sink = edges.length > 1 ? baseSink * (1 + (edgeIdx % 5) * 0.23) : baseSink
    const makeSinkPerpTool = (): Part | null => {
      const mitered = trimToolByMiterCuts(ops, buildRawTool(b0Perp, b1Perp, sink), miterCuts)
      return trimConcaveByLedgeWalls(ops, mitered, fs, edges)
    }
    const makeSinkDiagTool = (): Part | null => {
      const mitered = trimToolByMiterCuts(ops, buildRawTool(b0, b1, sink), miterCuts)
      return trimConcaveByLedgeWalls(ops, mitered, fs, edges)
    }
    tools.unshift(makeSinkPerpTool, makeSinkDiagTool)
  }
  const hasTangentArcPartner =
    edges.length > 1 &&
    e.vertices().some((v) =>
      v.edges().some((g) => g.geomType === 'circle' && edges.some((selEdge) => selEdge._identity() === g._identity()) && isTangentChainPartner(e, g, v.point)),
    )
  if (!(s < L0 - 1e-4 && s < L1 - 1e-4) && hasTangentArcPartner) {
    // When this straight concave edge joins a selected circular arc tangentially, offer a
    // full-radius tangent spandrel trimmed flush against the outer ledge wall(s) first so its
    // cross-section matches the adjacent circular arc seamlessly across the tangent junction.
    tools.unshift(() => {
      const fp0 = c.add(w0.mul(s))
      const fp1 = c.add(w1.mul(s))
      const fCenter = fp0.add(n0.mul(radius))
      const fMid = fCenter.add(n0.add(n1).neg().normalized().mul(radius))
      const fb0 = fp0.sub(n0.mul(eps))
      const fb1 = fp1.sub(n1.mul(eps))
      const raw = extrudeSection(ops, plane, c, x, y, e.length, fp0, fMid, fp1, fb1, cIn, fb0, continuity, fullness)
      return trimConcaveByLedgeWalls(ops, raw, fs, edges)
    })
  }
  return {
    mode: 'fuse',
    tools,
    maxVol: Math.max(1e-7, Math.max(triArea, 0.5 * s * s) * totalLen * 1.15),
  }
}

type Pt2 = [number, number]

function dot2(a: Pt2, b: Pt2): number {
  return a[0] * b[0] + a[1] * b[1]
}

function sub2(a: Pt2, b: Pt2): Pt2 {
  return [a[0] - b[0], a[1] - b[1]]
}

function add2(a: Pt2, b: Pt2): Pt2 {
  return [a[0] + b[0], a[1] + b[1]]
}

function scale2(a: Pt2, k: number): Pt2 {
  return [a[0] * k, a[1] * k]
}

function len2(a: Pt2): number {
  return Math.hypot(a[0], a[1])
}

function norm2(a: Pt2): Pt2 {
  const l = len2(a)
  return l > 1e-12 ? [a[0] / l, a[1] / l] : [0, 0]
}

function intersectLineLine2D(n0: Pt2, d0: number, n1: Pt2, d1: number): Pt2[] {
  const det = n0[0] * n1[1] - n0[1] * n1[0]
  if (Math.abs(det) <= 1e-7) return []
  return [[(d0 * n1[1] - n0[1] * d1) / det, (n0[0] * d1 - d0 * n1[0]) / det]]
}

function intersectLineCircle2D(n: Pt2, d: number, center: Pt2, r: number): Pt2[] {
  const signedDist = d - dot2(center, n)
  const dist = Math.abs(signedDist)
  if (dist > r + 1e-7) return []
  const q0 = add2(center, scale2(n, signedDist))
  const h = Math.sqrt(Math.max(0, r * r - dist * dist))
  if (h <= 1e-7) return [q0]
  const tau: Pt2 = [-n[1], n[0]]
  return [add2(q0, scale2(tau, h)), sub2(q0, scale2(tau, h))]
}

function intersectCircleCircle2D(c0: Pt2, r0: number, c1: Pt2, r1: number): Pt2[] {
  const diff = sub2(c1, c0)
  const d = len2(diff)
  if (d < 1e-9 || d > r0 + r1 + 1e-7 || d < Math.abs(r0 - r1) - 1e-7) return []
  const a = (r0 * r0 - r1 * r1 + d * d) / (2 * d)
  const h = Math.sqrt(Math.max(0, r0 * r0 - a * a))
  const ex = scale2(diff, 1 / d)
  const pMid = add2(c0, scale2(ex, a))
  if (h <= 1e-7) return [pMid]
  const ey: Pt2 = [-ex[1], ex[0]]
  return [add2(pMid, scale2(ey, h)), sub2(pMid, scale2(ey, h))]
}

function buildCurvedStraightFillet(
  part: Part,
  ops: ForgeOps,
  e: Edge,
  fs: readonly Face[],
  radius: number,
  isConvex: boolean,
): ForgeFilletOp | null {
  const c = e.start
  const t = e.end.sub(e.start).normalized()
  const kinds = fs.map((f) => f.geomType)
  if (!kinds.every((k) => k === 'plane' || k === 'cylinder')) return null
  if (!kinds.some((k) => k === 'cylinder')) return null

  const infos = fs.map((f) => f._surfaceInfo())
  for (let j = 0; j < 2; j++) {
    if (kinds[j] === 'cylinder') {
      const axis = new Vector(infos[j].placement.z_dir).normalized()
      if (Math.abs(axis.dot(t)) < 1 - 1e-4) return null
    }
  }

  const n0c = fs[0].normalAt(c)
  const n1c = fs[1].normalAt(c)
  const xRaw = Math.abs(t.z) < 0.9 ? t.cross(new Vector(0, 0, 1)) : t.cross(new Vector(1, 0, 0))
  const x = xRaw.normalized()
  const y = t.cross(x).normalized()

  const to2 = (v: Vector): Pt2 => [v.dot(x), v.dot(y)]
  const to3Rel = (p: Pt2): Vector => x.mul(p[0]).add(y.mul(p[1]))
  const to3 = (p: Pt2): Vector => c.add(to3Rel(p))

  const n2s = [norm2(to2(n0c)), norm2(to2(n1c))]

  type FaceSpec =
    | { kind: 'plane'; n: Pt2; dOff: number }
    | { kind: 'cylinder'; center: Pt2; rf: number; sCyl: number; rOff: number }

  const specs: FaceSpec[] = []
  for (let j = 0; j < 2; j++) {
    if (kinds[j] === 'plane') {
      specs.push({ kind: 'plane', n: n2s[j], dOff: isConvex ? -radius : radius })
    } else {
      const cWorld = new Vector(infos[j].placement.origin)
      const center = to2(cWorld.sub(c))
      const rf = fs[j].radius
      const sCyl = dot2(n2s[j], scale2(center, -1)) >= 0 ? 1 : -1
      const rOff = rf + sCyl * (isConvex ? -radius : radius)
      if (!(rOff > 1e-4)) return null
      specs.push({ kind: 'cylinder', center, rf, sCyl, rOff })
    }
  }

  let candidates: Pt2[] = []
  const s0 = specs[0]
  const s1 = specs[1]
  if (s0.kind === 'plane' && s1.kind === 'cylinder') {
    candidates = intersectLineCircle2D(s0.n, s0.dOff, s1.center, s1.rOff)
  } else if (s0.kind === 'cylinder' && s1.kind === 'plane') {
    candidates = intersectLineCircle2D(s1.n, s1.dOff, s0.center, s0.rOff)
  } else if (s0.kind === 'cylinder' && s1.kind === 'cylinder') {
    candidates = intersectCircleCircle2D(s0.center, s0.rOff, s1.center, s1.rOff)
  }
  if (candidates.length === 0) return null

  candidates.sort((a, b) => len2(a) - len2(b))

  const contactOf = (spec: FaceSpec, o2: Pt2): { p2: Pt2; n2: Pt2 } | null => {
    if (spec.kind === 'plane') {
      return { p2: sub2(o2, scale2(spec.n, spec.dOff)), n2: spec.n }
    }
    const radial = norm2(sub2(o2, spec.center))
    return {
      p2: add2(spec.center, scale2(radial, spec.rf)),
      n2: scale2(radial, spec.sCyl),
    }
  }

  for (const o2 of candidates) {
    const c0 = contactOf(s0, o2)
    const c1 = contactOf(s1, o2)
    if (!c0 || !c1) continue
    if (len2(c0.p2) <= 1e-4 || len2(c1.p2) <= 1e-4) continue

    const p0Rel = to3Rel(c0.p2)
    const p1Rel = to3Rel(c1.p2)
    const n0p = to3Rel(c0.n2).normalized()
    const n1p = to3Rel(c1.n2).normalized()

    if (!probeSide(part, e, p0Rel, n0p) || !probeSide(part, e, p1Rel, n1p)) continue

    const v0 = norm2(sub2(c0.p2, o2))
    const v1 = norm2(sub2(c1.p2, o2))
    const vMidSum = add2(v0, v1)
    if (len2(vMidSum) < 1e-6) continue
    const mid2 = add2(o2, scale2(norm2(vMidSum), radius))

    const p0 = to3(c0.p2)
    const p1 = to3(c1.p2)
    const arcMid = to3(mid2)

    const dTheta = Math.acos(Math.max(-1, Math.min(1, dot2(v0, v1))))
    const triArea = 0.5 * Math.abs(c0.p2[0] * c1.p2[1] - c0.p2[1] * c1.p2[0])
    const segArea = 0.5 * radius * radius * (dTheta - Math.sin(dTheta))
    const maxVol = Math.max(1e-7, (triArea + segArea + 0.5 * radius * radius) * e.length)

    if (isConvex) {
      const outDir = n0c.add(n1c).normalized()
      const compactPad = Math.min(Math.max(radius * 0.5, 0.5), 1.5)
      const widePad = Math.max(radius * 1.5, 1.5)
      const pads = widePad > compactPad + 0.1 ? [compactPad, widePad] : [widePad]

      const inwardBisector = p0Rel.add(p1Rel).normalized().mul(Math.min(radius * 0.25, 0.2))
      const marginStart = openAirEndMargin(part, e.start, t.neg(), inwardBisector, e.length)
      const marginEnd = openAirEndMargin(part, e.end, t, inwardBisector, e.length)
      const totalLen = e.length + marginStart + marginEnd
      const plane = new Plane(c.sub(t.mul(marginStart)), x, t)

      const tools: Array<() => Part | null> = pads.map((pad) => () => {
        const b0 = p0.add(n0p.mul(pad))
        const b1 = p1.add(n1p.mul(pad))
        const cornerOut = c.add(outDir.mul(pad * 2))
        return extrudeSection(ops, plane, c, x, y, totalLen, p0, arcMid, p1, b1, cornerOut, b0)
      })
      if (tools.length > 0) return { mode: 'cut', tools, maxVol }
    } else {
      const eps = Math.min(0.05, radius * 0.05)
      const b0 = p0.sub(n0p.mul(eps))
      const b1 = p1.sub(n1p.mul(eps))
      const cIn = c.sub(n0c.mul(eps)).sub(n1c.mul(eps))
      const plane = new Plane(c, x, t)
      return {
        mode: 'fuse',
        tools: [() => extrudeSection(ops, plane, c, x, y, e.length, p0, arcMid, p1, b1, cIn, b0)],
        maxVol,
      }
    }
  }
  return null
}

function buildFaceConsumingPairFillet(
  part: Part,
  ops: ForgeOps,
  edges: readonly Edge[],
  i: number,
  j: number,
  radius: number,
): ForgeFilletOp | null {
  const eA = edges[i]
  const eB = edges[j]
  const fsA = [...eA.faces()]
  const fsB = [...eB.faces()]
  if (eA.geomType !== 'line' || eB.geomType !== 'line') return null
  if (fsA.length !== 2 || fsB.length !== 2) return null
  if (eA.convexity !== 'convex' || eB.convexity !== 'convex') return null
  if (!(eA.length > 1e-4) || !(eB.length > 1e-4)) return null

  // Neither edge may share a vertex with any third selected edge outside the pair.
  const outsideIds = new Set(edges.filter((_, k) => k !== i && k !== j).map((g) => g._identity()))
  for (const v of [...eA.vertices(), ...eB.vertices()]) {
    if (v.edges().some((g) => outsideIds.has(g._identity()))) return null
  }

  const c = eA.start
  const t = eA.end.sub(c).normalized()
  const tB = eB.end.sub(eB.start).normalized()
  if (Math.abs(t.dot(tB)) < 0.999) return null

  const bS = eB.start.sub(c).dot(t)
  const bE = eB.end.sub(c).dot(t)
  if (Math.abs(Math.min(bS, bE)) > 1e-3 || Math.abs(Math.max(bS, bE) - eA.length) > 1e-3) {
    return null
  }

  const a0Id = fsA[0]._identity()
  const a1Id = fsA[1]._identity()
  const b0Id = fsB[0]._identity()
  const b1Id = fsB[1]._identity()
  const midInA = a0Id === b0Id || a0Id === b1Id ? 0 : a1Id === b0Id || a1Id === b1Id ? 1 : -1
  if (midInA < 0) return null
  const fMid = fsA[midInA]
  if (!fMid.isPlanar) return null
  const fA = fsA[1 - midInA]
  const midId = fMid._identity()
  const fB = b0Id === midId ? fsB[1] : fsB[0]
  if ((fA.geomType !== 'plane' && fA.geomType !== 'cylinder') || (fB.geomType !== 'plane' && fB.geomType !== 'cylinder')) {
    return null
  }

  const infoA = fA._surfaceInfo()
  const infoB = fB._surfaceInfo()
  if (fA.geomType === 'cylinder') {
    const axisA = new Vector(infoA.placement.z_dir).normalized()
    if (Math.abs(axisA.dot(t)) < 1 - 1e-4) return null
  }
  if (fB.geomType === 'cylinder') {
    const axisB = new Vector(infoB.placement.z_dir).normalized()
    if (Math.abs(axisB.dot(t)) < 1 - 1e-4) return null
  }

  const nMid = fMid.normalAt(c)
  const proj = eB.center().sub(c)
  const projPerp = proj.sub(t.mul(proj.dot(t)))
  const span = projPerp.sub(nMid.mul(projPerp.dot(nMid)))
  const w = span.length
  if (!(w > 1e-4)) return null

  const x = span.normalized()
  const y = t.cross(x).normalized()
  const to2 = (v: Vector): Pt2 => [v.dot(x), v.dot(y)]
  const to3Rel = (p: Pt2): Vector => x.mul(p[0]).add(y.mul(p[1]))
  const to3 = (p: Pt2): Vector => c.add(to3Rel(p))
  const nMid2 = norm2(to2(nMid))

  const eBMidPt = eB.pointAt(0.5)
  const eAMidPt = eA.pointAt(0.5)
  const nA3 = fA.normalAt(eAMidPt)
  const nB3 = fB.normalAt(eBMidPt)
  const thetaA = _radians(nA3.angleTo(nMid))
  const thetaB = _radians(nB3.angleTo(nMid))
  if (!(thetaA > 1e-3 && thetaA < Math.PI - 1e-3 && thetaB > 1e-3 && thetaB < Math.PI - 1e-3)) {
    return null
  }
  const sA = radius * Math.tan(thetaA / 2)
  const sB = radius * Math.tan(thetaB / 2)
  if (sA + sB < w - 1e-4) return null

  type PairFaceSpec =
    | { kind: 'plane'; n: Pt2; dOff: number }
    | { kind: 'cylinder'; center: Pt2; rf: number; sCyl: number; rOff: number }

  const makeSpec = (
    f: Face,
    info: ReturnType<Face['_surfaceInfo']>,
    pRef: Pt2,
    nRef3: Vector,
  ): PairFaceSpec | null => {
    const nRef = norm2(to2(nRef3))
    if (f.geomType === 'plane') {
      return { kind: 'plane', n: nRef, dOff: dot2(pRef, nRef) - radius }
    }
    const cWorld = new Vector(info.placement.origin)
    const center = to2(cWorld.sub(c))
    const rf = f.radius
    const sCyl = dot2(nRef, sub2(pRef, center)) >= 0 ? 1 : -1
    const rOff = rf - sCyl * radius
    if (!(rOff > 1e-4)) return null
    return { kind: 'cylinder', center, rf, sCyl, rOff }
  }

  const pRefA: Pt2 = [0, 0]
  const pRefB: Pt2 = [w, 0]
  const specA = makeSpec(fA, infoA, pRefA, nA3)
  const specB = makeSpec(fB, infoB, pRefB, nB3)
  if (!specA || !specB) return null

  let candidates: Pt2[] = []
  if (specA.kind === 'plane' && specB.kind === 'plane') {
    if (dot2(specA.n, specB.n) < -0.999) {
      if (Math.abs(w - 2 * radius) <= 1e-3) {
        candidates = [sub2([w / 2, 0], scale2(nMid2, radius))]
      } else {
        return null
      }
    } else {
      candidates = intersectLineLine2D(specA.n, specA.dOff, specB.n, specB.dOff)
    }
  } else if (specA.kind === 'plane' && specB.kind === 'cylinder') {
    candidates = intersectLineCircle2D(specA.n, specA.dOff, specB.center, specB.rOff)
  } else if (specA.kind === 'cylinder' && specB.kind === 'plane') {
    candidates = intersectLineCircle2D(specB.n, specB.dOff, specA.center, specA.rOff)
  } else if (specA.kind === 'cylinder' && specB.kind === 'cylinder') {
    candidates = intersectCircleCircle2D(specA.center, specA.rOff, specB.center, specB.rOff)
  }
  if (candidates.length === 0) return null

  candidates.sort((u, v) => len2(sub2(u, [w / 2, 0])) - len2(sub2(v, [w / 2, 0])))

  const contactOf = (spec: PairFaceSpec, o2: Pt2): { p2: Pt2; n2: Pt2 } => {
    if (spec.kind === 'plane') {
      return { p2: add2(o2, scale2(spec.n, radius)), n2: spec.n }
    }
    const radial = norm2(sub2(o2, spec.center))
    return { p2: add2(spec.center, scale2(radial, spec.rf)), n2: scale2(radial, spec.sCyl) }
  }

  for (const o2 of candidates) {
    const cA = contactOf(specA, o2)
    const cB = contactOf(specB, o2)
    if (dot2(cA.p2, nMid2) >= -1e-4 || dot2(cB.p2, nMid2) >= -1e-4) continue

    const pA_3 = to3(cA.p2)
    const pB_3 = to3(cB.p2)
    const nAp = to3Rel(cA.n2).normalized()
    const nBp = to3Rel(cB.n2).normalized()

    if (!probeSide(part, eA, to3Rel(cA.p2), nAp) || !probeSide(part, eB, to3Rel(sub2(cB.p2, pRefB)), nBp)) {
      continue
    }

    const vA = norm2(sub2(cA.p2, o2))
    const vB = norm2(sub2(cB.p2, o2))
    const vSum = add2(vA, vB)
    const midDir =
      len2(vSum) <= 1e-4
        ? nMid2
        : dot2(vSum, nMid2) >= 0
          ? norm2(vSum)
          : norm2(scale2(vSum, -1))
    const arcMid2 = add2(o2, scale2(midDir, radius))
    const arcMid_3 = to3(arcMid2)

    const eA_3 = to3(pRefA)
    const eB_3 = to3(pRefB)
    const inward = to3Rel(arcMid2).mul(0.5)
    const marginStart = openAirEndMargin(part, eA.start, t.neg(), inward, eA.length)
    const marginEnd = openAirEndMargin(part, eA.end, t, inward, eA.length)
    const totalLen = eA.length + marginStart + marginEnd
    const plane = new Plane(c.sub(t.mul(marginStart)), x, t)

    const compactPad = Math.min(Math.max(radius * 0.5, 0.25), 1.0)
    const widePad = Math.max(radius * 1.5, 1.0)
    const pads = widePad > compactPad + 0.05 ? [compactPad, widePad] : [widePad]

    const tools: Array<() => Part | null> = pads.map((pad) => () => {
      const backA = pA_3.add(nAp.mul(pad))
      const outerA = eA_3.add(nAp.mul(pad)).add(nMid.mul(pad))
      const outerB = eB_3.add(nBp.mul(pad)).add(nMid.mul(pad))
      const backB = pB_3.add(nBp.mul(pad))
      const loc = (p: Vector): [number, number, number] => [p.sub(c).dot(x), p.sub(c).dot(y), 0]
      try {
        const wire = ops.makeWireRaw([
          ThreePointArc(loc(pA_3), loc(arcMid_3), loc(pB_3)),
          Line(loc(pB_3), loc(backB)),
          Line(loc(backB), loc(outerB)),
          Line(loc(outerB), loc(outerA)),
          Line(loc(outerA), loc(backA)),
          Line(loc(backA), loc(pA_3)),
        ])
        return ops.makeSketchFromWires([wire], Plane.XY).on(plane).extrude(totalLen) as Part
      } catch (err) {
        if (!(err instanceof ModelingError) || _isCrash(err)) throw _crashOf(err)
        return null
      }
    })
    if (tools.length === 0) continue

    // Polygon area [0,0] -> pA -> pB -> [w,0] + upper cap of rolling ball.
    const polyPts: Pt2[] = [pRefA, cA.p2, cB.p2, pRefB]
    let twiceArea = 0
    for (let k = 0; k < polyPts.length; k++) {
      const a = polyPts[k]
      const b = polyPts[(k + 1) % polyPts.length]
      twiceArea += a[0] * b[1] - b[0] * a[1]
    }
    const maxVol = Math.max(1e-7, (Math.abs(twiceArea) * 0.5 + Math.PI * radius * radius * 0.5) * eA.length * 1.15)
    return { mode: 'cut', tools, maxVol }
  }

  return null
}

/**
 * Exact 360-degree cylinder-dome + tab envelope fillet for an open convex circular rim
 * joined to two parallel straight tab side edges on the same planar cap face.
 *
 * Instead of stopping the cylinder revolve at the tab junction and trying to miter/clip
 * straight tab cutters inside the bridge sector (which leaves petal slits and radial cliff
 * walls at large radii), this builds the exact De Morgan union `S_cyl_dome ∪ S_tab`
 * (full 360° revolved dome fused with the extruded filleted tab cross-section) and
 * intersects it with `part`. That preserves every hole/pocket on `part`, keeps a continuous
 * flat bridge at small/medium radii, and flows seamlessly into a full 360° dome at large radii.
 */
function buildCylinderTabEnvelopeFillet(
  part: Part,
  ops: ForgeOps,
  sel: readonly Edge[],
  radii: readonly number[],
  claimed: ReadonlySet<number>,
  arcIdx: number,
  continuity: ForgeContinuity = null,
  fullness = 1.0,
): { op: ForgeFilletOp; indices: [number, number, number] } | null {
  const eArc = sel[arcIdx]
  if (eArc.geomType !== 'circle' || eArc.convexity !== 'convex') return null
  if (eArc.start.sub(eArc.end).length <= 1e-3) return null // must be open arc meeting tab
  const radius = radii[arcIdx]
  if (!(radius > 1e-6)) return null

  const arcFs = [...eArc.faces()]
  if (arcFs.length !== 2) return null
  const fPlane = arcFs.find((f) => f.geomType === 'plane')
  const fCyl = arcFs.find((f) => f.geomType === 'cylinder')
  if (!fPlane || !fCyl) return null

  const center = eArc.arcCenter
  const rEdge = eArc.radius
  if (!(rEdge > 1e-4)) return null

  const eAxis = eArc.normal.normalized()
  const near = 1e-5 * Math.max(rEdge, 1)
  for (const f of arcFs) {
    const placement = f._surfaceInfo().placement
    if (!(Math.abs(new Vector(placement.z_dir).normalized().dot(eAxis)) > 1 - 1e-5)) return null
    if (f.geomType === 'cylinder') {
      const off = new Vector(placement.origin).sub(center)
      if (off.sub(eAxis.mul(off.dot(eAxis))).length > near) return null
    }
  }

  const c0 = eArc.pointAt(0)
  const ax = fPlane.normalAt(c0).normalized()
  const nCyl = fCyl.normalAt(c0).normalized()
  const q0 = c0.sub(center)
  const rad0 = q0.sub(ax.mul(q0.dot(ax))).normalized()
  if (nCyl.dot(rad0) < 0.99) return null // must be outer boss cylinder, not a hole

  const planeId = fPlane._identity()
  const arcStart = eArc.start
  const arcEnd = eArc.end

  // Locate two distinct unclaimed straight convex edges on `fPlane` (or any coplanar planar cap
  // face, e.g. imported STEP solids whose cap was split into coplanar faces) meeting
  // `arcStart` and `arcEnd`.
  const isCoplanarCap = (f: Face, pt: Vector): boolean => {
    if (f._identity() === planeId) return true
    if (!f.isPlanar) return false
    const fn = f.normalAt(pt).normalized()
    if (fn.dot(ax) < 0.9999) return false
    return Math.abs(pt.sub(center).dot(ax)) < 0.05
  }
  const findStraightAt = (pt: Vector, excludeIdx: number): { idx: number; dir: Vector; sideNormal: Vector } | null => {
    for (let i = 0; i < sel.length; i++) {
      if (i === arcIdx || i === excludeIdx || claimed.has(i)) continue
      if (Math.abs(radii[i] - radius) > 1e-5 * Math.max(1, radius)) continue
      const g = sel[i]
      if (!isStraightEdge(g) || g.convexity !== 'convex') continue
      const gFs = [...g.faces()]
      if (gFs.length !== 2) continue
      const mid = g.pointAt(0.5)
      const capFace = gFs.find((f) => isCoplanarCap(f, mid))
      if (!capFace) continue
      const fSide = gFs.find((f) => f !== capFace)
      if (!fSide || !fSide.isPlanar) continue
      const dS = g.start.distanceTo(pt)
      const dE = g.end.distanceTo(pt)
      if (dS > 0.05 && dE > 0.05) continue
      const dir = (dS <= dE ? g.end.sub(g.start) : g.start.sub(g.end)).normalized()
      const sideNormal = fSide.normalAt(mid).normalized()
      if (Math.abs(sideNormal.dot(ax)) > 1e-3) continue
      return { idx: i, dir, sideNormal }
    }
    return null
  }

  const m1 = findStraightAt(arcStart, -1)
  if (!m1) return null
  const m2 = findStraightAt(arcEnd, m1.idx)
  if (!m2) return null

  // Both straight tab edges must run parallel outward away from the cylinder in the same direction.
  if (m1.dir.dot(m2.dir) < 0.99) return null
  const uHat = m1.dir.add(m2.dir).normalized()
  const vHat = ax.cross(uHat).normalized()
  // The exposed cylinder arc midpoint should lie behind the tab (on the -uHat side)
  if (eArc.pointAt(0.5).sub(center).dot(uHat) >= 0) return null

  const v1 = arcStart.sub(center).dot(vHat)
  const v2 = arcEnd.sub(center).dot(vHat)
  const vPos = Math.max(v1, v2)
  const vNeg = Math.min(v1, v2)
  const tabWidth = vPos - vNeg
  if (!(tabWidth > 0.5 && tabWidth < 2 * rEdge - 0.1)) return null
  const hTab = tabWidth * 0.5
  const vMid = (vPos + vNeg) * 0.5
  const rFlat = Math.max(0, rEdge - radius)
  // Below (rEdge - hTab + 2.5), the cylinder's flat top plateau (R_cyl - r) is near or wider
  // than hTab, so standard per-edge cutters have no overlap slit and avoid coplanar-plateau
  // tangency in cylDome.fuse(tabSolid). Above that threshold, the unified envelope handles both
  // flat-bridge (r < hTab) and full-dome (r >= hTab) radii seamlessly with zero slits.
  if (rFlat > hTab - 2.5) return null

  // Verify the two side walls face outward along +vHat and -vHat respectively
  const nPos = v1 >= v2 ? m1.sideNormal : m2.sideNormal
  const nNeg = v1 >= v2 ? m2.sideNormal : m1.sideNormal
  if (nPos.dot(vHat) < 0.99 || nNeg.dot(vHat) > -0.99) return null

  // Safety check: confirm every vertex of `part` stays below `fPlane` and within the
  // (cylinder R_cyl) ∪ (tab strip u >= 0, v in [vNeg, vPos]) footprint so intersecting the
  // envelope can never clip off an unrelated boss or side flange elsewhere on the solid.
  let wMin = 0
  let uMax = rEdge
  for (const vtx of part.vertices()) {
    const rel = new Vector(vtx.x, vtx.y, vtx.z).sub(center)
    const u = rel.dot(uHat)
    const v = rel.dot(vHat)
    const w = rel.dot(ax)
    if (w > 0.1) return null
    if (w < wMin) wMin = w
    if (u > uMax) uMax = u
    const inCyl = u * u + v * v <= (rEdge + 0.5) * (rEdge + 0.5)
    const inTab = u >= -0.5 && v >= vNeg - 0.5 && v <= vPos + 0.5
    if (!inCyl && !inTab) return null
  }

  const isCustomProfile = (continuity !== null && continuity !== 'G1') || Math.abs(fullness - 1.0) > 1e-3
  const isOverCenterBoss = radius >= rEdge - 1e-3
  const k = Math.SQRT1_2
  const zBot = Math.min(wMin - 10, -radius - 10)
  const zBotTab = zBot - 1.0
  const cylH = -zBot
  const tabLen = Math.max(uMax + 10, rEdge + 10)
  const compactPad = Math.min(Math.max(radius * 0.25, 0.25), 2.0)

  const buildTabWire = (): Edge[] | null => {
    if (radius < hTab - 1e-3) {
      // Flat-topped filleted tab cross-section: keeps an exact continuous flat bridge across
      // [-xFlat, +xFlat] while blending smoothly into the 360° cylinder torus with zero slits.
      const xFlat = hTab - radius
      const rightMid: [number, number, number] = [hTab - radius * (1 - k), -radius * (1 - k), 0]
      const leftMid: [number, number, number] = [-(hTab - radius * (1 - k)), -radius * (1 - k), 0]
      return [
        buildFilletProfileCurve([hTab, -radius, 0], rightMid, [xFlat, 0, 0], [hTab, 0, 0], continuity, fullness),
        Line([xFlat, 0, 0], [-xFlat, 0, 0]),
        buildFilletProfileCurve([-xFlat, 0, 0], leftMid, [-hTab, -radius, 0], [-hTab, 0, 0], continuity, fullness),
        Line([-hTab, -radius, 0], [-hTab, zBotTab, 0]),
        Line([-hTab, zBotTab, 0], [hTab, zBotTab, 0]),
        Line([hTab, zBotTab, 0], [hTab, -radius, 0]),
      ]
    }
    if (!isCustomProfile) {
      const wPeak = -radius + Math.sqrt(Math.max(0, radius * radius - (radius - hTab) * (radius - hTab)))
      const thPeak = Math.acos(Math.max(-1, Math.min(1, (radius - hTab) / radius)))
      const thMid = thPeak * 0.5
      const yM = hTab - radius + radius * Math.cos(thMid)
      const wM = -radius + radius * Math.sin(thMid)
      return [
        ThreePointArc([hTab, -radius, 0], [yM, wM, 0], [0, wPeak, 0]),
        ThreePointArc([0, wPeak, 0], [-yM, wM, 0], [-hTab, -radius, 0]),
        Line([-hTab, -radius, 0], [-hTab, zBotTab, 0]),
        Line([-hTab, zBotTab, 0], [hTab, zBotTab, 0]),
        Line([hTab, zBotTab, 0], [hTab, -radius, 0]),
      ]
    }
    // Arched G2/G3/Custom tab: split the exact Bezier profile at x = 0 via De Casteljau bisection.
    const fullPts = buildFilletBezierPoints([hTab, -radius, 0], [hTab - radius, 0, 0], [hTab, 0, 0], continuity, fullness)
    const evalX = (t: number): number => {
      let cur = fullPts.map((p) => p[0])
      while (cur.length > 1) {
        const next: number[] = []
        for (let i = 0; i < cur.length - 1; i++) next.push(cur[i] + (cur[i + 1] - cur[i]) * t)
        cur = next
      }
      return cur[0]
    }
    let loT = 0
    let hiT = 1
    for (let it = 0; it < 28; it++) {
      const midT = (loT + hiT) * 0.5
      if (evalX(midT) > 0) loT = midT
      else hiT = midT
    }
    const rightPts = splitBezierFirstHalf(fullPts, (loT + hiT) * 0.5)
    rightPts[rightPts.length - 1] = [0, rightPts[rightPts.length - 1][1], 0]
    const leftPts = rightPts
      .slice()
      .reverse()
      .map((p) => [-p[0], p[1], 0] as [number, number, number])
    return [
      Bezier(rightPts),
      Bezier(leftPts),
      Line([-hTab, -radius, 0], [-hTab, zBotTab, 0]),
      Line([-hTab, zBotTab, 0], [hTab, zBotTab, 0]),
      Line([hTab, zBotTab, 0], [hTab, -radius, 0]),
    ]
  }

  const buildTabSolid = (uStart: number): Part | null => {
    const tabEdges = buildTabWire()
    if (!tabEdges) return null
    const tabPlane = new Plane(center.add(uHat.mul(uStart)).add(vHat.mul(vMid)), vHat, uHat)
    return ops
      .makeSketchFromWires([ops.makeWireRaw(tabEdges)], Plane.XY)
      .on(tabPlane)
      .extrude(tabLen) as Part
  }

  const buildDirectCylDome = (seamAngleRad: number): Part => {
    const rCenter = rEdge - radius
    const rIn = isOverCenterBoss ? 0 : rCenter
    const zEnd = isOverCenterBoss
      ? -radius + Math.sqrt(Math.max(0, radius * radius - rCenter * rCenter))
      : 0
    const aStart: [number, number, number] = [rEdge, -radius, 0]
    const aEnd: [number, number, number] = [rIn, zEnd, 0]
    let aMid: [number, number, number]
    if (isOverCenterBoss) {
      const thetaEnd = Math.acos(Math.max(-1, Math.min(1, -rCenter / radius)))
      const thetaMid = thetaEnd * 0.5
      aMid = [rCenter + radius * Math.cos(thetaMid), -radius + radius * Math.sin(thetaMid), 0]
    } else {
      aMid = [rEdge - radius * (1 - k), -radius * (1 - k), 0]
    }
    const profileEdge = isOverCenterBoss
      ? ThreePointArc(aStart, aMid, aEnd)
      : buildFilletProfileCurve(aStart, aMid, aEnd, [rEdge, 0, 0], continuity, fullness)
    const domeEdges: Edge[] = [
      profileEdge,
      ...(rIn > 1e-4 ? [Line(aEnd, [0, zEnd, 0])] : []),
      Line([0, zEnd, 0], [0, zBot, 0]),
      Line([0, zBot, 0], [rEdge, zBot, 0]),
      Line([rEdge, zBot, 0], aStart),
    ]
    const backRadial = uHat
      .mul(-Math.cos(seamAngleRad))
      .add(vHat.mul(Math.sin(seamAngleRad)))
      .normalized()
    const revPlane = new Plane(center, backRadial, backRadial.cross(ax))
    return ops
      .makeSketchFromWires([ops.makeWireRaw(domeEdges)], Plane.XY)
      .on(revPlane)
      .revolve(new Axis(center, ax), 360) as Part
  }

  const buildCutCylDome = (): Part => {
    const cylBasePlane = new Plane(center.add(ax.mul(zBot)), vHat, ax)
    const cylWire = ops.makeWireRaw([
      ThreePointArc([rEdge, 0, 0], [0, rEdge, 0], [-rEdge, 0, 0]),
      ThreePointArc([-rEdge, 0, 0], [0, -rEdge, 0], [rEdge, 0, 0]),
    ])
    const cylBlank = ops.makeSketchFromWires([cylWire], Plane.XY).on(cylBasePlane).extrude(cylH) as Part

    const rCenter = rEdge - radius
    const rIn = isOverCenterBoss ? 1e-3 : rCenter
    const zEnd = isOverCenterBoss
      ? -radius + Math.sqrt(Math.max(0, radius * radius - (rIn - rCenter) * (rIn - rCenter)))
      : 0
    const rOut = rEdge + compactPad
    const aStart: [number, number, number] = [rEdge, -radius, 0]
    const aEnd: [number, number, number] = [rIn, zEnd, 0]
    let aMid: [number, number, number]
    if (isOverCenterBoss) {
      const thetaEnd = Math.acos(Math.max(-1, Math.min(1, (rIn - rCenter) / radius)))
      const thetaMid = thetaEnd * 0.5
      aMid = [rCenter + radius * Math.cos(thetaMid), -radius + radius * Math.sin(thetaMid), 0]
    } else {
      aMid = [rEdge - radius * (1 - k), -radius * (1 - k), 0]
    }
    const profileEdge = isOverCenterBoss
      ? ThreePointArc(aStart, aMid, aEnd)
      : buildFilletProfileCurve(aStart, aMid, aEnd, [rEdge, 0, 0], continuity, fullness)
    const cutWire = ops.makeWireRaw([
      profileEdge,
      Line(aEnd, [rIn, compactPad, 0]),
      Line([rIn, compactPad, 0], [rOut, compactPad, 0]),
      Line([rOut, compactPad, 0], [rOut, -radius, 0]),
      Line([rOut, -radius, 0], aStart),
    ])
    const backRadial = uHat.neg()
    const revPlane = new Plane(center, backRadial, backRadial.cross(ax))
    const cylCutter360 = ops
      .makeSketchFromWires([cutWire], Plane.XY)
      .on(revPlane)
      .revolve(new Axis(center, ax), 360) as Part
    return cylBlank.cut(cylCutter360)
  }

  const rawTools: Array<() => Part | null> = [
    // Primary: direct 360° revolve (zero Booleans for cylDome, fast and clean for Circ/G2/G3).
    () => {
      try {
        const cylDome = buildDirectCylDome(0)
        const tabSolid = buildTabSolid(0.5)
        return tabSolid ? cylDome.fuse(tabSolid) : null
      } catch (err) {
        if (!(err instanceof ModelingError) || _isCrash(err)) throw _crashOf(err)
        return null
      }
    },
    // Fallback 1: rotated back seam + offset tab start plane to clear tangent coincidences.
    () => {
      try {
        const cylDome = buildDirectCylDome(0.35)
        const tabSolid = buildTabSolid(Math.min(rEdge * 0.15, 2.5))
        return tabSolid ? cylDome.fuse(tabSolid) : null
      } catch (err) {
        if (!(err instanceof ModelingError) || _isCrash(err)) throw _crashOf(err)
        return null
      }
    },
    // Fallback 2: cylinder blank cut by 360° torus cutter.
    () => {
      try {
        const cylDome = buildCutCylDome()
        const tabSolid = buildTabSolid(0.5)
        return tabSolid ? cylDome.fuse(tabSolid) : null
      } catch (err) {
        if (!(err instanceof ModelingError) || _isCrash(err)) throw _crashOf(err)
        return null
      }
    },
  ]

  // Verify at least one envelope builds cleanly before claiming these 3 edges; if fuse() fails
  // at a knife-edge transition radius, return null so per-edge Forge cutters handle it cleanly.
  // Use `_shapeProblem() === null` (0.02ms) instead of `env.isValid()` (~20ms volume+gap pass)
  // because `cylDome.fuse(tabSolid)` already verified manifold soundness in `_booleanProblem`.
  let firstEnv: Part | null = null
  let firstIdx = -1
  for (let ti = 0; ti < rawTools.length; ti++) {
    const env = rawTools[ti]()
    const shapeProb = env ? (env as unknown as { _shapeProblem?: () => string | null })._shapeProblem?.() : 'null'
    if (env && shapeProb === null) {
      firstEnv = env
      firstIdx = ti
      break
    }
  }
  if (!firstEnv) return null
  const tools: Array<() => Part | null> = [() => firstEnv, ...rawTools.slice(firstIdx + 1)]

  const maxVol = Math.max(1e-7, (Math.PI * rEdge * rEdge + tabWidth * tabLen) * Math.min(radius, cylH) * 1.2)
  return {
    op: { mode: 'intersect', tools, maxVol },
    indices: [arcIdx, m1.idx, m2.idx],
  }
}

interface CylinderPlaneArcSpec {
  fs: Face[]
  fCyl: Face
  fPlane: Face | null
  fRev: Face | null
  kind: 'convex' | 'concave'
  center: Vector
  rEdge: number
  ax: Vector
  isHole: boolean
  sweep: ArcSweepInfo
}

function extractCircularArcSpec(e: Edge): CylinderPlaneArcSpec | null {
  const fs = [...e.faces()]
  if (fs.length !== 2) return null
  const kind = e.convexity
  if (kind !== 'convex' && kind !== 'concave') return null

  const fCyl = fs.find((f) => f.geomType === 'cylinder')
  if (!fCyl) return null
  const fOther = fs[0]._f === fCyl._f ? fs[1] : fs[0]
  const fPlane = fOther.geomType === 'plane' ? fOther : null
  const fRev = fOther.geomType === 'revolution' || fOther.geomType === 'torus' ? fOther : null
  if (!fPlane && !fRev) return null

  let center: Vector
  let rEdge: number
  let eAxis: Vector

  if (e.geomType === 'circle') {
    center = e.arcCenter
    rEdge = e.radius
    if (!(rEdge > 1e-4)) return null
    eAxis = e.normal.normalized()
    const near = 1e-6 * Math.max(rEdge, 1)
    for (const f of fs) {
      const placement = f._surfaceInfo().placement
      if (!(Math.abs(new Vector(placement.z_dir).normalized().dot(eAxis)) > 1 - 1e-6)) return null
      if (f.geomType !== 'plane') {
        const off = new Vector(placement.origin).sub(center)
        if (off.sub(eAxis.mul(off.dot(eAxis))).length > near) return null
      }
    }
  } else {
    // SMLib's Boolean intersector frequently emits exact cylinder+plane intersection arcs as
    // NURBS `bspline` edges. Recover the exact analytic circle from the cylinder & plane faces.
    if (!fPlane) return null
    const cylPlacement = fCyl._surfaceInfo().placement
    const plPlacement = fPlane._surfaceInfo().placement
    const cylOrigin = new Vector(cylPlacement.origin)
    const cylAxis = new Vector(cylPlacement.z_dir).normalized()
    const plOrigin = new Vector(plPlacement.origin)
    const plNorm = new Vector(plPlacement.z_dir).normalized()
    rEdge = fCyl.radius
    if (!(rEdge > 1e-4) || Math.abs(cylAxis.dot(plNorm)) < 1 - 1e-4) return null
    center = cylOrigin.add(cylAxis.mul(plOrigin.sub(cylOrigin).dot(cylAxis)))
    eAxis = cylAxis
    const rTol = Math.max(0.05, rEdge * 2e-3)
    for (const t of [0, 0.25, 0.5, 0.75, 1]) {
      const q = e.pointAt(t).sub(center)
      const axErr = Math.abs(q.dot(eAxis))
      const radErr = Math.abs(q.sub(eAxis.mul(q.dot(eAxis))).length - rEdge)
      if (axErr > 0.05 || radErr > rTol) return null
    }
  }

  const c = e.pointAt(0)
  const nOther = fOther.normalAt(c).normalized()
  const nCyl = fCyl.normalAt(c).normalized()
  if (Math.abs(nOther.dot(eAxis)) < 0.99) return null
  const ax = nOther
  const sweep = arcSweepInfo(e, center, ax, rEdge)
  if (!sweep) return null

  const q = c.sub(center)
  const radial0 = q.sub(ax.mul(q.dot(ax))).normalized()
  const sRad = nCyl.dot(radial0)
  if (Math.abs(sRad) < 0.99) return null
  const isHole = sRad < 0

  return { fs, fCyl, fPlane, fRev, kind, center, rEdge, ax, isHole, sweep }
}

function buildCircularEdgeFilletFromSpec(
  ops: ForgeOps,
  spec: CylinderPlaneArcSpec,
  radius: number,
  sel: readonly Edge[],
  continuity: ForgeContinuity = null,
  fullness = 1.0,
): ForgeFilletOp | null {
  if (!(radius > 1e-6)) return null
  const { fs, fPlane, fRev, kind, center, rEdge, ax, isHole, sweep } = spec
  const radialPerp = ax.cross(sweep.radialStart).normalized()
  const isCustomProfile = (continuity !== null && continuity !== 'G1') || Math.abs(fullness - 1.0) > 1e-3

  // Coaxial concave boss rising off the tangent crest of an earlier revolved/torus fillet:
  // solve exact rolling-ball tangency between cylinder r = rEdge and torus crest (rEdge, -rTor).
  if (fRev) {
    if (kind !== 'concave' || isHole || !sweep.isFullCircle) return null
    const c = center.add(sweep.radialStart.mul(rEdge))
    const revOrigin = new Vector(fRev._surfaceInfo().placement.origin)
    const rTor = Math.abs(c.sub(revOrigin).dot(ax))
    if (!(rTor > 0.1)) return null
    const revBb = fRev.bbox()
    const cProj = c.dot(ax)
    const bbMin = Math.min(revBb.min.dot(ax), revBb.max.dot(ax))
    const bbMax = Math.max(revBb.min.dot(ax), revBb.max.dot(ax))
    // Verify the revolved fillet extends strictly on the -ax (solid) side of the crest by ~rTor.
    if (Math.abs(cProj - bbMin - rTor) > Math.max(0.25, rTor * 0.08) && Math.abs(bbMax - cProj - rTor) > Math.max(0.25, rTor * 0.08)) {
      return null
    }
    const zc = Math.sqrt(rTor * rTor + 2 * rTor * radius) - rTor
    const frac = rTor / (rTor + radius)
    const tR = rEdge + frac * radius
    const tZ = -rTor + frac * (zc + rTor)
    if (!(zc > 1e-4) || !(tR > rEdge + 1e-4) || !(tZ < 0 && tZ > -rTor + 1e-3)) return null
    const d1x = -1
    const d1z = 0
    const d2x = -radius / (rTor + radius)
    const d2z = -(zc + rTor) / (rTor + radius)
    const ml = Math.hypot(d1x + d2x, d1z + d2z)
    if (!(ml > 1e-6)) return null
    const midR = rEdge + radius + ((d1x + d2x) / ml) * radius
    const midZ = zc + ((d1z + d2z) / ml) * radius
    const emb = Math.min(rTor * 0.25, radius * 0.25, 0.5)
    const rIn = Math.max(1e-3, rEdge - emb)
    const zBot = Math.max(-rTor + 1e-3, tZ - emb)
    // Exact intersection of the cylinder line r = rEdge and the tangent line to the flange torus
    // at (tR, tZ), so G2/G3/Custom Bezier profiles meet both surfaces tangentially.
    const zCorner = tZ + ((tR - rEdge) * (tR - rEdge)) / Math.max(1e-4, tZ + rTor)
    const sinkRev = Math.min(2e-3, emb * 0.25)
    const seamAnglesRev = [0.4, 0, 1.1]
    const revTools: Array<() => Part | null> = []
    const revSinks = isCustomProfile ? [sinkRev, 0] : [0, sinkRev]
    for (const sink of revSinks) {
      for (const ang of seamAnglesRev) {
        const radial =
          ang === 0
            ? sweep.radialStart
            : sweep.radialStart.mul(Math.cos(ang)).add(radialPerp.mul(Math.sin(ang))).normalized()
        const plane = new Plane(center, radial, radial.cross(ax))
        revTools.push(() => {
          try {
            const arcStart: [number, number, number] = [rEdge - sink, zc - sink, 0]
            const arcMid: [number, number, number] = [midR - sink, midZ - sink, 0]
            const arcEnd: [number, number, number] = [tR - sink, tZ - sink, 0]
            const cornerPt: [number, number, number] = [rEdge - sink, zCorner - sink, 0]
            const p1: [number, number, number] = [rIn, zBot, 0]
            const p2: [number, number, number] = [rIn, zc - sink, 0]
            const profileEdge = buildFilletProfileCurve(arcStart, arcMid, arcEnd, cornerPt, continuity, fullness)
            const wire = ops.makeWireRaw([profileEdge, Line(arcEnd, p1), Line(p1, p2), Line(p2, arcStart)])
            return ops
              .makeSketchFromWires([wire], Plane.XY)
              .on(plane)
              .revolve(new Axis(center, sweep.revAxisDir), 360) as Part
          } catch (err) {
            if (!(err instanceof ModelingError) || _isCrash(err)) throw _crashOf(err)
            return null
          }
        })
      }
    }
    const maxVolRev = 2 * Math.PI * (rEdge + radius * 0.5) * radius * radius
    return { mode: 'fuse', tools: revTools, maxVol: maxVolRev }
  }

  // For a convex boss or concave hole, the rolling ball center moves toward the axis;
  // allow equal-radius spherical corners AND over-center radii (radius > rEdge) on convex bosses
  // by clipping the revolved profile cleanly at r = 1e-3 off the axis so it never self-intersects.
  const isOverCenterBoss = kind === 'convex' && !isHole && radius >= rEdge - 1e-3
  const movesInward = (kind === 'convex' && !isHole) || (kind === 'concave' && isHole)
  if (movesInward && !isOverCenterBoss && radius >= rEdge - 1e-3) return null

  // For open concave arcs on a planar ledge, check if either open endpoint terminates on a
  // convex outer planar wall of `fPlane` (e.g. a cylinder exiting the side of an overhanging
  // block). Extending the revolve past that wall and trimming with `trimConcaveByLedgeWalls`
  // makes the fillet end flush against the oblique wall instead of sticking out or leaving a gap.
  let extStartRad = 0
  let extEndRad = 0
  if (!sweep.isFullCircle && kind === 'concave' && fPlane) {
    const fPlaneNorm = fPlane.normalAt().normalized()
    const selIds = new Set(sel.map((se) => se._identity()))
    const incidentIds = new Set(fs.map((f) => f._f))
    const outerWalls: Array<{ origin: Vector; normal: Vector }> = []
    const seenWalls = new Set<number>()
    for (const g of fPlane.edges()) {
      if (selIds.has(g._identity()) || g.convexity !== 'convex') continue
      for (const nb of g.faces()) {
        if (nb._f === fPlane._f || incidentIds.has(nb._f) || seenWalls.has(nb._f) || !nb.isPlanar || !(nb.area > 1e-4)) continue
        const nbNorm = nb.normalAt().normalized()
        if (Math.abs(nbNorm.dot(fPlaneNorm)) > 0.25) continue
        const nbOrigin = nb.center()
        const cutsSel = sel.some(
          (se) => se.start.sub(nbOrigin).dot(nbNorm) > 1e-2 || se.end.sub(nbOrigin).dot(nbNorm) > 1e-2,
        )
        if (cutsSel) continue
        seenWalls.add(nb._f)
        outerWalls.push({ origin: nbOrigin, normal: nbNorm })
      }
    }
    if (outerWalls.length > 0) {
      const rStartPt = center.add(sweep.radialStart.mul(rEdge))
      const rEndVec = sweep.radialStart.mul(Math.cos(sweep.sweepRad)).add(radialPerp.mul(Math.sin(sweep.sweepRad)))
      const rEndPt = center.add(rEndVec.mul(rEdge))
      const extAngle = Math.min(0.65, Math.asin(Math.min(0.92, (radius + 0.5) / rEdge)) + 0.12)
      const maxExtra = Math.max(0, (356 * Math.PI) / 180 - sweep.sweepRad)
      if (outerWalls.some((w) => Math.abs(rStartPt.sub(w.origin).dot(w.normal)) < 0.15)) {
        extStartRad = Math.min(extAngle, maxExtra * 0.5)
      }
      if (outerWalls.some((w) => Math.abs(rEndPt.sub(w.origin).dot(w.normal)) < 0.15)) {
        extEndRad = Math.min(extAngle, Math.max(0, maxExtra - extStartRad))
      }
    }
  }

  const k = Math.SQRT1_2
  const compactPad = Math.min(Math.max(radius * 0.25, 0.25), 2.0)
  const widePad = Math.max(radius * 0.6, 1.0)
  const pads = widePad > compactPad + 0.05 ? [compactPad, widePad] : [widePad]
  // For full circles include a rotated seam angle (0.4 rad) so the revolve seam avoids
  // cube face normals / diagonals. Open arcs always start at `sweep.radialStart` (or extended).
  const seamAngles = sweep.isFullCircle ? [0.4, 0] : [0]
  const sweepVariants: Array<{ startOffsetRad: number; sweepDeg: number }> =
    extStartRad > 0 || extEndRad > 0
      ? [
          {
            startOffsetRad: -extStartRad,
            sweepDeg: ((sweep.sweepRad + extStartRad + extEndRad) * 180) / Math.PI,
          },
          { startOffsetRad: 0, sweepDeg: sweep.sweepDeg },
        ]
      : [{ startOffsetRad: 0, sweepDeg: sweep.sweepDeg }]
  const sinkVariants = kind === 'concave' && isCustomProfile ? [2e-3, 0] : [0]

  const rawTools: Array<() => Part | null> = []
  const tools: Array<() => Part | null> = []
  for (const sv of sweepVariants) {
    for (const rawSink of sinkVariants) {
      for (const ang of seamAngles) {
        const totalAng = ang + sv.startOffsetRad
        const radial =
          totalAng === 0
            ? sweep.radialStart
            : sweep.radialStart.mul(Math.cos(totalAng)).add(radialPerp.mul(Math.sin(totalAng))).normalized()
        const plane = new Plane(center, radial, radial.cross(ax))
        for (const pad of pads) {
          const makeRaw = (): Part | null => {
            try {
              let arcStart: [number, number, number]
              let arcMid: [number, number, number]
              let arcEnd: [number, number, number]
              let cornerPt: [number, number, number] = [rEdge, 0, 0]
              let p1: [number, number, number]
              let p2: [number, number, number]
              let p3: [number, number, number]

              if (kind === 'convex' && isHole) {
                // Solid is at r > rEdge, z < 0. Cut spandrel on r in [rInner, rEdge + R], z in [-R, +pad].
                const rInner = Math.max(1e-3, rEdge - Math.min(pad, rEdge * 0.5))
                const rOut = rEdge + radius
                arcStart = [rEdge, -radius, 0]
                arcMid = [rEdge + radius * (1 - k), -radius * (1 - k), 0]
                arcEnd = [rOut, 0, 0]
                p1 = [rOut, pad, 0]
                p2 = [rInner, pad, 0]
                p3 = [rInner, -radius, 0]
              } else if (kind === 'convex' && !isHole) {
                // Boss top rim: solid is at r < rEdge, z < 0. Cut spandrel on r in [rIn, rEdge + pad], z in [-R, +pad].
                const rCenter = rEdge - radius
                const rIn = isOverCenterBoss ? 1e-3 : rCenter
                const zEnd = isOverCenterBoss
                  ? -radius + Math.sqrt(Math.max(0, radius * radius - (rIn - rCenter) * (rIn - rCenter)))
                  : 0
                const rOut = rEdge + pad
                arcStart = [rEdge, -radius, 0]
                if (isOverCenterBoss) {
                  const thetaEnd = Math.acos(Math.max(-1, Math.min(1, (rIn - rCenter) / radius)))
                  const thetaMid = thetaEnd * 0.5
                  arcMid = [rCenter + radius * Math.cos(thetaMid), -radius + radius * Math.sin(thetaMid), 0]
                } else {
                  arcMid = [rEdge - radius * (1 - k), -radius * (1 - k), 0]
                }
                arcEnd = [rIn, zEnd, 0]
                p1 = [rIn, pad, 0]
                p2 = [rOut, pad, 0]
                p3 = [rOut, -radius, 0]
              } else if (kind === 'concave' && !isHole) {
                // Boss base fillet: air is at r > rEdge, z > 0. Fuse spandrel slightly embedded into solid.
                const emb = Math.min(pad * 0.25, rEdge * 0.25, 0.25)
                const sink = Math.min(rawSink, emb * 0.25)
                const rIn = Math.max(1e-3, rEdge - emb)
                const rOut = rEdge + radius - sink
                arcStart = [rEdge - sink, radius - sink, 0]
                arcMid = [rEdge + radius * (1 - k) - sink, radius * (1 - k) - sink, 0]
                arcEnd = [rOut, -sink, 0]
                cornerPt = [rEdge - sink, -sink, 0]
                p1 = [rOut, -emb, 0]
                p2 = [rIn, -emb, 0]
                p3 = [rIn, radius - sink, 0]
              } else {
                // Concave hole bottom: air is at r < rEdge, z > 0. Fuse spandrel slightly embedded into solid.
                const emb = Math.min(pad * 0.25, 0.25)
                const sink = Math.min(rawSink, emb * 0.25)
                const rIn = rEdge - radius + sink
                const rOut = rEdge + emb
                arcStart = [rEdge + sink, radius - sink, 0]
                arcMid = [rEdge - radius * (1 - k) + sink, radius * (1 - k) - sink, 0]
                arcEnd = [rIn, -sink, 0]
                cornerPt = [rEdge + sink, -sink, 0]
                p1 = [rIn, -emb, 0]
                p2 = [rOut, -emb, 0]
                p3 = [rOut, radius - sink, 0]
              }

              const profileEdge = isOverCenterBoss
                ? ThreePointArc(arcStart, arcMid, arcEnd)
                : buildFilletProfileCurve(arcStart, arcMid, arcEnd, cornerPt, continuity, fullness)
              const wire = ops.makeWireRaw([
                profileEdge,
                Line(arcEnd, p1),
                Line(p1, p2),
                Line(p2, p3),
                Line(p3, arcStart),
              ])
              return ops
                .makeSketchFromWires([wire], Plane.XY)
                .on(plane)
                .revolve(new Axis(center, sweep.revAxisDir), sv.sweepDeg) as Part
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
    }
  }

  const spandrelArea = (1 - Math.PI / 4) * radius * radius
  const effSweepRad = sweep.sweepRad + extStartRad + extEndRad
  const maxVol = Math.max(1e-7, effSweepRad * (rEdge + radius) * spandrelArea * 1.25)
  return {
    mode: kind === 'convex' ? 'cut' : 'fuse',
    tools,
    maxVol,
    rawFuseClip: kind === 'concave' ? { tools: rawTools, faces: fs } : undefined,
  }
}

function buildCircularEdgeFillet(
  ops: ForgeOps,
  e: Edge,
  radius: number,
  sel: readonly Edge[],
  continuity: ForgeContinuity = null,
  fullness = 1.0,
): ForgeFilletOp | null {
  const spec = extractCircularArcSpec(e)
  if (!spec) return null
  return buildCircularEdgeFilletFromSpec(ops, spec, radius, sel, continuity, fullness)
}

/**
 * Merge contiguous selected edges lying on the same cylinder+plane circle (including split
 * NURBS `bspline` segments and tiny Boolean seam slivers) into a single continuous revolved
 * sweep so multi-segment open/closed circular seams build as one clean fillet.
 */
function buildMergedCoCircularFillets(
  ops: ForgeOps,
  sel: readonly Edge[],
  radii: readonly number[],
  claimed: ReadonlySet<number>,
  continuity: ForgeContinuity = null,
  fullness = 1.0,
): Array<{ op: ForgeFilletOp; indices: number[] }> {
  interface GroupEntry {
    idx: number
    spec: CylinderPlaneArcSpec
    radius: number
  }
  const groups = new Map<string, GroupEntry[]>()
  for (let i = 0; i < sel.length; i++) {
    if (claimed.has(i)) continue
    const spec = extractCircularArcSpec(sel[i])
    if (!spec || !spec.fPlane || spec.sweep.isFullCircle) continue
    const key = `${spec.fCyl._f}:${spec.fPlane._f}:${spec.kind}:${Math.round(radii[i] * 1e4)}`
    const arr = groups.get(key)
    if (arr) arr.push({ idx: i, spec, radius: radii[i] })
    else groups.set(key, [{ idx: i, spec, radius: radii[i] }])
  }

  const out: Array<{ op: ForgeFilletOp; indices: number[] }> = []
  for (const entries of groups.values()) {
    if (entries.length < 2) continue
    const first = entries[0].spec
    const ax = first.ax
    const rEdge = first.rEdge
    const ref = Math.abs(ax.x) < 0.9 ? new Vector(1, 0, 0) : new Vector(0, 1, 0)
    const uRef = ax.cross(ref).normalized()
    const vRef = ax.cross(uRef).normalized()

    const rawSegs = entries.map((ent) => {
      let a0 = Math.atan2(ent.spec.sweep.radialStart.dot(vRef), ent.spec.sweep.radialStart.dot(uRef))
      if (a0 < 0) a0 += 2 * Math.PI
      return {
        idx: ent.idx,
        a0,
        a1: a0 + ent.spec.sweep.sweepRad,
        spec: ent.spec,
        radius: ent.radius,
      }
    })
    rawSegs.sort((a, b) => a.a0 - b.a0)

    const gapTol = Math.max(0.015, 0.15 / rEdge)
    interface Run {
      a0: number
      a1: number
      indices: number[]
      spec: CylinderPlaneArcSpec
      radius: number
    }
    const runs: Run[] = []
    for (const seg of rawSegs) {
      const prev = runs.length > 0 ? runs[runs.length - 1] : null
      if (prev && seg.a0 <= prev.a1 + gapTol) {
        prev.a1 = Math.max(prev.a1, seg.a1)
        prev.indices.push(seg.idx)
      } else {
        runs.push({ a0: seg.a0, a1: seg.a1, indices: [seg.idx], spec: seg.spec, radius: seg.radius })
      }
    }
    // Wrap-merge last run into first run across the 0 / 2pi seam if contiguous.
    if (runs.length > 1) {
      const last = runs[runs.length - 1]
      const head = runs[0]
      if (head.a0 + 2 * Math.PI <= last.a1 + gapTol) {
        last.a1 = Math.max(last.a1, head.a1 + 2 * Math.PI)
        last.indices.push(...head.indices)
        runs.shift()
      }
    }

    for (const run of runs) {
      if (run.indices.length < 2) continue
      const totalSweep = Math.min(2 * Math.PI, run.a1 - run.a0)
      const isFullCircle = totalSweep >= 2 * Math.PI - gapTol
      const radialStart = uRef.mul(Math.cos(run.a0)).add(vRef.mul(Math.sin(run.a0))).normalized()
      const mergedSweep: ArcSweepInfo = {
        isFullCircle,
        radialStart,
        revAxisDir: ax,
        sweepRad: isFullCircle ? 2 * Math.PI : totalSweep,
        sweepDeg: isFullCircle ? 360 : (totalSweep * 180) / Math.PI,
      }
      const mergedSpec: CylinderPlaneArcSpec = { ...run.spec, sweep: mergedSweep }
      const op = buildCircularEdgeFilletFromSpec(ops, mergedSpec, run.radius, sel, continuity, fullness)
      if (op) out.push({ op, indices: run.indices })
    }
  }
  return out
}

function buildStraightEdgeFillet(
  part: Part,
  ops: ForgeOps,
  edges: readonly Edge[],
  i: number,
  radius: number,
  continuity: ForgeContinuity = null,
  fullness = 1.0,
): ForgeFilletOp | null {
  const e = edges[i]
  const fs = [...e.faces()]
  if (!isStraightEdge(e) || fs.length !== 2) return null
  const kind = e.convexity
  if (kind !== 'convex' && kind !== 'concave') return null

  const others = new Map(edges.filter((_, j) => j !== i).map((g) => [g._identity(), g]))
  for (const v of e.vertices()) {
    const shared = v.edges().filter((g) => others.has(g._identity()))
    if (shared.length === 0) continue
    const allCompatible = shared.every((g) => {
      if (isTangentChainPartner(e, g, v.point)) return true
      if (
        kind === 'concave' &&
        fs.every((f) => f.isPlanar) &&
        g.geomType === 'line' &&
        g.convexity === 'concave' &&
        [...g.faces()].every((f) => f.isPlanar)
      ) {
        return true
      }
      if (
        kind === 'convex' &&
        fs.every((f) => f.isPlanar) &&
        g.geomType === 'circle' &&
        g.convexity === 'convex'
      ) {
        const gFaces = [...g.faces()]
        const sharesPlane = gFaces.some((gf) => gf.isPlanar && fs.some((ef) => ef._f === gf._f))
        const hasCyl = gFaces.some((gf) => gf.geomType === 'cylinder')
        if (sharesPlane && hasCyl) return true
      }
      return (
        kind === 'convex' &&
        fs.every((f) => f.isPlanar) &&
        g.geomType === 'line' &&
        g.convexity === 'convex' &&
        [...g.faces()].every((f) => f.isPlanar)
      )
    })
    if (!allCompatible) return null
  }

  if (fs.every((f) => f.isPlanar)) {
    if (kind === 'convex') {
      const isCustomProfile = (continuity !== null && continuity !== 'G1') || Math.abs(fullness - 1.0) > 1e-3
      return (
        (isCustomProfile ? null : buildConvexCliffRollover(part, ops, e, fs, radius)) ??
        buildConvexPlanarFillet(part, ops, e, fs, radius, edges, i, continuity, fullness)
      )
    }
    return buildConcavePlanarFillet(part, ops, e, fs, radius, edges, continuity, fullness, i)
  }

  return buildCurvedStraightFillet(part, ops, e, fs, radius, kind === 'convex')
}

/**
 * General Forge solver for an overflowing concave chain of edges (lines, circular arcs,
 * elliptical arcs, or splines) lying on a common planar host face `H`.
 *
 * When a concave fillet overflows one or more planar ledge walls of `H` (e.g. an angled
 * rounded handle meeting a thin bracket whose top/bottom wall is closer than the setback),
 * SMLib refuses the fillet. Extending `H` temporarily with a backing pad strictly behind `H`
 * lets SMLib build the exact multi-edge G1/G2 fillet natively, after which each overflowing
 * ledge wall trims the pad and fillet overhang flush (never cutting any boss face).
 */
let _inOverflowingChain = false
let _inMixedTwoPass = false

/**
 * When a selection includes a 3-way mixed corner where selected concave edge(s) and
 * selected convex edge(s) meet at a shared vertex (e.g. a pocket's vertical concave corner
 * meeting two convex rim edges, or a cylinder+tab vertical concave junction meeting the rim),
 * applying independent per-edge Forge cutters chops a jagged staircase through the corner.
 * Instead, sequence the fillet in two clean passes:
 *   Pass 1: fillet the concave corner edges first (turning the sharp inside crease into a
 *           smooth tangent fillet face with a curved bridge edge on the cap).
 *   Pass 2: re-locate the surviving convex edges plus the new smooth bridge edge(s) on the
 *           cap and fillet them together as a smooth tangent chain.
 */
function applyMixedCornerTwoPassFillet(
  part: Part,
  sel: readonly Edge[],
  radii: readonly number[],
  continuity: ForgeContinuity,
  fullness: number,
): { attempted: boolean; result: Part | null } {
  if (_inMixedTwoPass || sel.length < 2) return { attempted: false, result: null }

  const concaveIdx = new Set<number>()
  const mixedVerts: Vector[] = []
  for (let i = 0; i < sel.length; i++) {
    if (sel[i].convexity !== 'concave') continue
    const ei = sel[i]
    for (let j = 0; j < sel.length; j++) {
      if (i === j || sel[j].convexity !== 'convex') continue
      const ej = sel[j]
      for (const pi of [ei.start, ei.end]) {
        for (const pj of [ej.start, ej.end]) {
          if (pi.distanceTo(pj) < 0.05) {
            concaveIdx.add(i)
            mixedVerts.push(pi)
          }
        }
      }
    }
  }
  if (concaveIdx.size === 0 || concaveIdx.size === sel.length) {
    return { attempted: false, result: null }
  }

  const pass1Indices: number[] = []
  const pass2OrigIndices: number[] = []
  for (let i = 0; i < sel.length; i++) {
    if (concaveIdx.has(i)) pass1Indices.push(i)
    else pass2OrigIndices.push(i)
  }
  if (pass1Indices.length === 0 || pass2OrigIndices.length === 0) {
    return { attempted: false, result: null }
  }

  interface Pass2Spec {
    radius: number
    convexity: string
    isLine: boolean
    p0: Vector
    p1: Vector
    dir: Vector | null
    minProj: number
    maxProj: number
    isCircle: boolean
    arcCenter: Vector | null
    arcAxis: Vector | null
    arcRadius: number
    samples: Vector[]
  }
  const pass2Specs: Pass2Spec[] = pass2OrigIndices.map((idx) => {
    const e = sel[idx]
    const isLine = isStraightEdge(e)
    const p0 = e.start
    const p1 = e.end
    const chord = p1.sub(p0)
    const dir = isLine && chord.length > 1e-6 ? chord.normalized() : null
    const proj0 = dir ? p0.dot(dir) : 0
    const proj1 = dir ? p1.dot(dir) : 0
    const isCircle = !isLine && e.geomType === 'circle'
    return {
      radius: radii[idx],
      convexity: e.convexity,
      isLine,
      p0,
      p1,
      dir,
      minProj: Math.min(proj0, proj1),
      maxProj: Math.max(proj0, proj1),
      isCircle,
      arcCenter: isCircle ? e.arcCenter : null,
      arcAxis: isCircle ? e.normal.normalized() : null,
      arcRadius: isCircle ? e.radius : 0,
      samples: [e.pointAt(0.2), e.pointAt(0.5), e.pointAt(0.8)],
    }
  })

  const maxConcaveR = Math.max(...pass1Indices.map((i) => radii[i]))
  const baseOpts: Record<string, unknown> = { propagate: false, fullness }
  if (continuity !== null) baseOpts.continuity = continuity

  _inMixedTwoPass = true
  try {
    const p1Edges = pass1Indices.map((i) => sel[i])
    const p1Radii = pass1Indices.map((i) => radii[i])
    const afterConcave = part.fillet(p1Edges, p1Radii, baseOpts as never)
    if (!afterConcave.isValid()) return { attempted: true, result: null }

    const candEdges = [...afterConcave.edges()]
    const matchedIdx = new Set<number>()
    const pass2Edges: Edge[] = []
    const pass2Radii: number[] = []

    for (const spec of pass2Specs) {
      for (let c = 0; c < candEdges.length; c++) {
        if (matchedIdx.has(c)) continue
        const cand = candEdges[c]
        if (cand.convexity !== spec.convexity) continue
        let hit = false
        if (spec.isLine && spec.dir) {
          if (isStraightEdge(cand)) {
            const cChord = cand.end.sub(cand.start)
            if (cChord.length > 1e-4) {
              const cDir = cChord.normalized()
              if (Math.abs(cDir.dot(spec.dir)) > 0.998) {
                const mid = cand.pointAt(0.5)
                const rel = mid.sub(spec.p0)
                const along = rel.dot(spec.dir)
                const perp = rel.sub(spec.dir.mul(along)).length
                if (perp < 0.08) {
                  const cp0 = cand.start.dot(spec.dir)
                  const cp1 = cand.end.dot(spec.dir)
                  const ov = Math.min(spec.maxProj, Math.max(cp0, cp1)) - Math.max(spec.minProj, Math.min(cp0, cp1))
                  if (ov > 1e-3) hit = true
                }
              }
            }
          }
        } else if (spec.isCircle && spec.arcCenter && spec.arcAxis) {
          if (
            cand.geomType === 'circle' &&
            Math.abs(cand.radius - spec.arcRadius) < 0.08 &&
            cand.arcCenter.distanceTo(spec.arcCenter) < 0.08 &&
            Math.abs(cand.normal.normalized().dot(spec.arcAxis)) > 0.998
          ) {
            hit = true
          }
        } else {
          const cMid = cand.pointAt(0.5)
          if (spec.samples.some((sp) => cMid.distanceTo(sp) < 0.15)) hit = true
        }
        if (hit) {
          matchedIdx.add(c)
          pass2Edges.push(cand)
          pass2Radii.push(spec.radius)
        }
      }
    }
    if (pass2Edges.length === 0) return { attempted: true, result: null }

    // Include new smooth curved bridge edges created on the cap by Pass 1 connecting two matched pass2 edges.
    const matchedCount = pass2Edges.length
    const nearMixedVert = (p: Vector) => mixedVerts.some((mv) => p.distanceTo(mv) <= maxConcaveR * 2.5 + 1.0)
    const findTouchedRadii = (pt: Vector): number[] => {
      const found: number[] = []
      for (let k = 0; k < matchedCount; k++) {
        const me = pass2Edges[k]
        if (me.start.distanceTo(pt) < 0.08 || me.end.distanceTo(pt) < 0.08) {
          found.push(pass2Radii[k])
        }
      }
      return found
    }
    for (let c = 0; c < candEdges.length; c++) {
      if (matchedIdx.has(c)) continue
      const cand = candEdges[c]
      if (cand.convexity !== 'convex') continue
      if (!nearMixedVert(cand.pointAt(0.5))) continue
      const rStart = findTouchedRadii(cand.start)
      const rEnd = findTouchedRadii(cand.end)
      if (rStart.length > 0 && rEnd.length > 0) {
        matchedIdx.add(c)
        pass2Edges.push(cand)
        pass2Radii.push((rStart[0] + rEnd[0]) * 0.5)
      }
    }

    let finalSolid = afterConcave.fillet(pass2Edges, pass2Radii, baseOpts as never)
    // SMLib's G3 corner solver sporadically fails at fullness=1.0 and drops to a high-face
    // Forge fallback whereas fullness=0.9 solves the exact native G3 corner cleanly.
    if (
      continuity === 'G3' &&
      Math.abs(fullness - 1.0) < 1e-6 &&
      finalSolid.faces().length > afterConcave.faces().length + pass2Edges.length + 2
    ) {
      try {
        const softer = afterConcave.fillet(pass2Edges, pass2Radii, { ...baseOpts, fullness: 0.9 } as never)
        if (softer.isValid() && softer.faces().length < finalSolid.faces().length) {
          finalSolid = softer
        }
      } catch {
        // Keep finalSolid if softer fullness also fails.
      }
    }
    if (!finalSolid.isValid()) return { attempted: true, result: null }
    if ([...finalSolid.solids()].length !== [...part.solids()].length) return { attempted: true, result: null }
    return { attempted: true, result: finalSolid }
  } catch {
    return { attempted: true, result: null }
  } finally {
    _inMixedTwoPass = false
  }
}
let _forgePreviewMode = false
let _lastOpUsedForge = false
/** Persistent per-(brepId, selKey) Forge zone cache (small bounded LRU): once native SMLib
 * fails and Forge succeeds at `minRadius` on an immutable B-Rep Part, subsequent drag frames
 * AND the final Commit/Apply at `r >= minRadius` jump straight to Forge without burning
 * 150-500ms on a doomed native SMLib attempt. Keyed by unique immutable `_h.id` so it can
 * never go stale across geometry edits. */
const _forgeZoneCache = new Map<string, number>()
const _MAX_FORGE_ZONE_ENTRIES = 24
/** Cached coarse/fine input volumes by immutable B-Rep id so repeated preview frames never
 * re-integrate the unchanged input solid's volume. */
const _partVolCache = new Map<string, number>()
const _MAX_VOL_CACHE_ENTRIES = 32

function cachedPartVolume(part: Part, propAcc: number): number {
  const key = `${part._h.id}:${propAcc}`
  const hit = _partVolCache.get(key)
  if (hit !== undefined) return hit
  const vol = Number(part._props(propAcc).volume)
  if (_partVolCache.size >= _MAX_VOL_CACHE_ENTRIES) {
    const oldest = _partVolCache.keys().next().value
    if (oldest !== undefined) _partVolCache.delete(oldest)
  }
  _partVolCache.set(key, vol)
  return vol
}

/**
 * Enable fast live-drag preview mode for Kernos Forge + Part.fillet/chamfer:
 * skips expensive strict `check(2)` passes and secondary candidate retries during
 * throwaway interactive drag frames. Always disable before final commits.
 */
export function setForgePreviewMode(enabled: boolean): void {
  _forgePreviewMode = enabled
}

export function isForgePreviewMode(): boolean {
  return _forgePreviewMode
}

export function shouldSkipNativeInForgePreview(brepId: number, selKey: string, maxRadius: number): boolean {
  const minRadius = _forgeZoneCache.get(`${brepId}:${selKey}`)
  return minRadius !== undefined && maxRadius >= minRadius - 1e-4
}

export function noteForgePreviewFallback(brepId: number, selKey: string, maxRadius: number): void {
  const key = `${brepId}:${selKey}`
  const existing = _forgeZoneCache.get(key)
  if (existing === undefined) {
    if (_forgeZoneCache.size >= _MAX_FORGE_ZONE_ENTRIES) {
      const oldest = _forgeZoneCache.keys().next().value
      if (oldest !== undefined) _forgeZoneCache.delete(oldest)
    }
    _forgeZoneCache.set(key, maxRadius)
  } else if (maxRadius < existing) {
    _forgeZoneCache.set(key, maxRadius)
  }
}

export function resetForgeUsed(): void {
  _lastOpUsedForge = false
}

export function markForgeUsed(): void {
  _lastOpUsedForge = true
}

export function consumeForgeUsed(): boolean {
  const used = _lastOpUsedForge
  _lastOpUsedForge = false
  return used
}

function applyOverflowingConcavePlanarChain(
  part: Part,
  ops: ForgeOps,
  sel: readonly Edge[],
  radii: readonly number[],
  fullness: number,
): Part | null {
  if (_inOverflowingChain) return null
  if (sel.length === 0) return null
  if (!sel.every((e) => e.convexity === 'concave')) return null

  _inOverflowingChain = true
  try {
    return _applyOverflowingConcavePlanarChainInner(part, ops, sel, radii, fullness)
  } finally {
    _inOverflowingChain = false
  }
}

function _applyOverflowingConcavePlanarChainInner(
  part: Part,
  ops: ForgeOps,
  sel: readonly Edge[],
  radii: readonly number[],
  fullness: number,
): Part | null {

  // Find a common planar host face H shared by every selected edge.
  const firstPlanar = [...sel[0].faces()].filter((f) => f.isPlanar)
  const host = firstPlanar.find((cand) =>
    sel.every((e) => [...e.faces()].some((f) => f._f === cand._f)),
  )
  if (!host) return null

  const nH = host.normalAt().normalized()
  const oH = host.center()
  const ref = Math.abs(nH.x) < 0.9 ? new Vector(1, 0, 0) : new Vector(0, 1, 0)
  const uH = nH.cross(ref).normalized()
  const vH = nH.cross(uH).normalized()

  const maxR = Math.max(...radii)
  const selIds = new Set(sel.map((e) => e._identity()))
  const bossFacesMap = new Map<number, Face>()
  let suMin = Infinity
  let suMax = -Infinity
  let svMin = Infinity
  let svMax = -Infinity
  const selPts: Vector[] = []

  for (const e of sel) {
    for (const f of e.faces()) {
      if (f._f !== host._f) bossFacesMap.set(f._f, f)
    }
    for (const pt of [e.start, e.center(), e.end]) {
      selPts.push(pt)
      const rel = pt.sub(oH)
      const pu = rel.dot(uH)
      const pv = rel.dot(vH)
      if (pu < suMin) suMin = pu
      if (pu > suMax) suMax = pu
      if (pv < svMin) svMin = pv
      if (pv > svMax) svMax = pv
    }
  }
  const bossFaces = [...bossFacesMap.values()]

  // Collect planar ledge walls bordering host H that the fillet may overflow.
  const ledgeWalls: Array<{ face: Face; origin: Vector; normal: Vector }> = []
  const seenWallIds = new Set<number>()
  for (const g of host.edges()) {
    if (selIds.has(g._identity())) continue
    for (const nb of g.faces()) {
      if (nb._f === host._f || bossFacesMap.has(nb._f) || seenWallIds.has(nb._f)) continue
      if (!nb.isPlanar) continue
      const nW = nb.normalAt().normalized()
      const dot = nW.dot(nH)
      if (Math.abs(dot) > 0.99) continue
      seenWallIds.add(nb._f)
      const oW = nb.center()
      let maxOut = -Infinity
      for (const pt of selPts) {
        const d = pt.sub(oW).dot(nW)
        if (d > maxOut) maxOut = d
      }
      // Points on H have (pt - oW) · nW <= 0; distance to W is -maxOut.
      if (-maxOut <= maxR * 3.5) {
        ledgeWalls.push({ face: nb, origin: oW, normal: nW })
      }
    }
  }
  if (ledgeWalls.length === 0) return null

  // Determine safe backing thickness strictly behind H (inside plate thickness).
  let minBackDepth = Infinity
  for (const f of part.faces()) {
    if (f._f === host._f || !f.isPlanar) continue
    const fn = f.normalAt().normalized()
    if (fn.dot(nH) > -0.95) continue
    const depth = oH.sub(f.center()).dot(nH)
    if (depth > 0.1 && depth < minBackDepth) minBackDepth = depth
  }
  const padThick = Number.isFinite(minBackDepth)
    ? Math.min(1.5, Math.max(0.4, minBackDepth * 0.75))
    : 1.5

  const padMargin = Math.max(maxR * 2.2, 6)
  const puMin = suMin - padMargin
  const puMax = suMax + padMargin
  const pvMin = svMin - padMargin
  const pvMax = svMax + padMargin

  const padPlane = new Plane(oH.sub(nH.mul(padThick)), uH, nH)
  const padWire = ops.makeWireRaw([
    Line([puMin, pvMin, 0], [puMax, pvMin, 0]),
    Line([puMax, pvMin, 0], [puMax, pvMax, 0]),
    Line([puMax, pvMax, 0], [puMin, pvMax, 0]),
    Line([puMin, pvMax, 0], [puMin, pvMin, 0]),
  ])

  let pad: Part
  let extended: Part
  let filleted: Part
  try {
    pad = ops.makeSketchFromWires([padWire], Plane.XY).on(padPlane).extrude(padThick) as Part
    extended = part.fuse(pad)
    const extEdges = [...extended.edges()]
    const matched: Edge[] = []
    for (const orig of sel) {
      const mOrig = orig.center()
      let best: Edge | null = null
      let bestD = 0.05
      for (const cand of extEdges) {
        if (cand.geomType !== orig.geomType || cand.convexity !== 'concave') continue
        const d = cand.center().sub(mOrig).length
        if (d < bestD) {
          bestD = d
          best = cand
        }
      }
      if (!best) return null
      matched.push(best)
    }
    filleted = extended.fillet(matched, radii, { propagate: false, fullness })
  } catch (err) {
    if (!(err instanceof ModelingError) || _isCrash(err)) throw _crashOf(err)
    return null
  }

  // Trim pad & fillet overhang flush against each overflowing ledge wall.
  const padBox = pad.bbox()
  const extRegionCorners: Vector[] = []
  for (const px of [padBox.min.x, padBox.max.x]) {
    for (const py of [padBox.min.y, padBox.max.y]) {
      for (const pz of [padBox.min.z, padBox.max.z]) {
        const pt = new Vector(px, py, pz)
        extRegionCorners.push(pt)
        extRegionCorners.push(pt.add(nH.mul(maxR * 4)))
      }
    }
  }

  let cur = filleted
  // Remove any part of the temporary backing pad that protruded outside `part`
  // (e.g. below a flat bottom face separated from `H` by a bevel/slant) so no pad
  // sliver ever remains behind `H`.
  try {
    const padExtra = pad.cut(part)
    if (padExtra.volume > 1e-6) {
      cur = cur.cut(padExtra)
    }
  } catch (err) {
    if (!(err instanceof ModelingError) || _isCrash(err)) throw _crashOf(err)
  }
  for (const lw of ledgeWalls) {
    const nW = lw.normal
    const oW = lw.origin
    const wRef = Math.abs(nW.x) < 0.9 ? new Vector(1, 0, 0) : new Vector(0, 1, 0)
    const uW = nW.cross(wRef).normalized()
    const vW = nW.cross(uW).normalized()

    let wuMin = Infinity
    let wuMax = -Infinity
    let wvMin = Infinity
    let wvMax = -Infinity
    let wnMax = 0
    for (const pt of extRegionCorners) {
      const rel = pt.sub(oW)
      const pu = rel.dot(uW)
      const pv = rel.dot(vW)
      const pn = rel.dot(nW)
      if (pu < wuMin) wuMin = pu
      if (pu > wuMax) wuMax = pu
      if (pv < wvMin) wvMin = pv
      if (pv > wvMax) wvMax = pv
      if (pn > wnMax) wnMax = pn
    }
    if (wnMax <= 1e-4) continue

    const wMargin = 1.0
    const cutDepth = Math.max(wnMax + 4, maxR * 4 + 4)
    const wPlane = new Plane(oW, uW, nW)
    const wWire = ops.makeWireRaw([
      Line([wuMin - wMargin, wvMin - wMargin, 0], [wuMax + wMargin, wvMin - wMargin, 0]),
      Line([wuMax + wMargin, wvMin - wMargin, 0], [wuMax + wMargin, wvMax + wMargin, 0]),
      Line([wuMax + wMargin, wvMax + wMargin, 0], [wuMin - wMargin, wvMax + wMargin, 0]),
      Line([wuMin - wMargin, wvMax + wMargin, 0], [wuMin - wMargin, wvMin - wMargin, 0]),
    ])

    try {
      let wallCutter = ops.makeSketchFromWires([wWire], Plane.XY).on(wPlane).extrude(cutDepth) as Part
      // Never clip any planar boss face that extends onto the air side of this ledge wall.
      for (const bf of bossFaces) {
        if (!bf.isPlanar) continue
        const bN = bf.normalAt().normalized()
        // Only shield boss faces that face outward along this ledge wall's direction.
        if (bN.dot(nW) <= 0.2) continue
        const bVerts = [...bf.vertices()].map((v) => v.point)
        if (!bVerts.some((p) => p.sub(oW).dot(nW) > 1e-3)) continue
        const bO = bf.center()
        wallCutter = wallCutter.split(new Plane(bO, undefined, bN.neg()), 'below')
      }
      cur = cur.cut(wallCutter)
    } catch (err) {
      if (!(err instanceof ModelingError) || _isCrash(err)) throw _crashOf(err)
      return null
    }
  }

  const inputStrict = part.isValid({ strict: true })
  const beforeSolids = [...part.solids()].length
  const beforeVol = Number(part._props(1e-6).volume)
  const afterVol = Number(cur._props(1e-6).volume)
  const isClean =
    cur.isValid({ strict: true }) ||
    (cur.isValid() &&
      (!inputStrict || !cur.check().some((p) => !/EvalSTEP|EvalNurb/i.test(p.message))) &&
      !cur.check().some((p) => /bad orientation|zero area/i.test(p.message)))
  if (
    isClean &&
    [...cur.solids()].length === beforeSolids &&
    afterVol > beforeVol + 1e-6
  ) {
    return cur
  }
  return null
}

/**
 * Rolling-ball concave fillet for a straight edge where a planar face meets an
 * extruded curved/B-spline face (whose cross-section lies in the plane perpendicular
 * to the edge). Solves the exact 2D rolling-ball tangency against the cross-section
 * curve via 1D bisection using exact analytic surface normals, then extrudes the
 * spandrel filler with an exact circular arc face of radius `r`.
 */
function buildPlaneExtrudedCurveFillet(
  _part: Part,
  ops: ForgeOps,
  edge: Edge,
  r: number,
): ForgeFilletOp | null {
  if (!isStraightEdge(edge) || !(r > 1e-6)) return null
  const faces = [...edge.faces()]
  if (faces.length !== 2) return null
  let fPlane: Face | null = null
  let fCurved: Face | null = null
  if (faces[0].isPlanar && !faces[1].isPlanar) {
    fPlane = faces[0]
    fCurved = faces[1]
  } else if (faces[1].isPlanar && !faces[0].isPlanar) {
    fPlane = faces[1]
    fCurved = faces[0]
  } else {
    return null
  }
  // Cylindrical/toroidal pairs are already handled by buildStraightEdgeFillet.
  if (fCurved.geomType === 'cylinder' || fCurved.geomType === 'cone' || fCurved.geomType === 'sphere') {
    return null
  }

  const A = edge.start
  const B = edge.end
  const diff = B.sub(A)
  const L = diff.length
  if (!(L > 1e-5)) return null
  const axis = diff.mul(1 / L)

  let nPlane: Vector
  try {
    nPlane = fPlane.normalAt(edge.pointAt(0.5)).normalized()
  } catch {
    return null
  }
  if (Math.abs(nPlane.dot(axis)) > 1e-3) return null

  // Find the cross-section boundary edge of `fCurved` lying in the plane through `A` ⊥ `axis`.
  let cEdge: Edge | null = null
  let cReverse = false
  for (const g of fCurved.edges()) {
    if (g._identity() === edge._identity()) continue
    const dStart = g.start.sub(A).length
    const dEnd = g.end.sub(A).length
    if (dStart > 1e-3 && dEnd > 1e-3) continue
    // Verify the entire curve lies in the plane through A perpendicular to axis.
    let planar = true
    for (const t of [0, 0.25, 0.5, 0.75, 1]) {
      const p = g.pointAt(t)
      if (Math.abs(p.sub(A).dot(axis)) > 1e-2) {
        planar = false
        break
      }
    }
    if (!planar) continue
    cEdge = g
    cReverse = dEnd < dStart
    break
  }
  if (!cEdge) return null

  // Verify fCurved is an extrusion along `axis` (surface normals perpendicular to `axis`).
  try {
    const midPt = cEdge.pointAt(0.5).add(axis.mul(L * 0.5))
    const midN = fCurved.normalAt(midPt).normalized()
    if (Math.abs(midN.dot(axis)) > 1e-2) return null
  } catch {
    return null
  }

  // Build 2D cross-section frame at A with normal = axis, yDir = nPlane (pointing into open air
  // above fPlane), and xDir pointing along fPlane away from the edge into fPlane's interior.
  let xDir = nPlane.cross(axis).normalized()
  const planeCenter = fPlane.center()
  if (planeCenter.sub(A).dot(xDir) < 0) {
    xDir = xDir.mul(-1)
  }
  const yDir = nPlane

  const to2D = (p: Vector): [number, number] => {
    const d = p.sub(A)
    return [d.dot(xDir), d.dot(yDir)]
  }

  const evalCurve = (s: number): { pt: [number, number]; n: [number, number] } | null => {
    const t = cReverse ? 1 - s : s
    try {
      const p3 = cEdge!.pointAt(t)
      // Evaluate surface normal at mid-span along axis so it is strictly interior to fCurved.
      const n3 = fCurved!.normalAt(p3.add(axis.mul(L * 0.5))).normalized()
      const nu = n3.dot(xDir)
      const nv = n3.dot(yDir)
      const nLen = Math.hypot(nu, nv)
      if (nLen < 1e-6) return null
      return { pt: to2D(p3), n: [nu / nLen, nv / nLen] }
    } catch {
      return null
    }
  }

  // Confirm this is a concave edge: probing slightly into open air (+yDir and +nCurved near corner)
  // must lie outside the solid, while moving along cEdge near s=0 enters v > 0 (above fPlane).
  const probeStart = evalCurve(0.02)
  if (!probeStart) return null
  if (probeStart.pt[1] <= 1e-5) return null // curve does not rise into open air above fPlane

  // Solve g(s) = P_v(s) + r * N_v(s) - r = 0 for concave rolling-ball tangency.
  // The ball center is O(s) = P(s) + r * N(s) = (u_center, r), tangent to fPlane at (u_center, 0).
  const SAMPLES = 96
  const evalG = (s: number): { g: number; uCenter: number; pt: [number, number]; n: [number, number] } | null => {
    const ev = evalCurve(s)
    if (!ev) return null
    const uCenter = ev.pt[0] + r * ev.n[0]
    const vCenter = ev.pt[1] + r * ev.n[1]
    return { g: vCenter - r, uCenter, pt: ev.pt, n: ev.n }
  }

  let sRoot: number | null = null
  let prevS = 0.002
  let prev = evalG(prevS)
  for (let k = 1; k <= SAMPLES; k += 1) {
    const curS = Math.min(0.995, (k / SAMPLES) * 0.995)
    const cur = evalG(curS)
    if (prev && cur) {
      if ((prev.g <= 0 && cur.g >= 0) || (prev.g >= 0 && cur.g <= 0)) {
        let lo = prevS
        let hi = curS
        let gLo = prev.g
        for (let it = 0; it < 32; it += 1) {
          const mid = 0.5 * (lo + hi)
          const evM = evalG(mid)
          if (!evM) break
          if ((gLo <= 0 && evM.g <= 0) || (gLo >= 0 && evM.g >= 0)) {
            lo = mid
            gLo = evM.g
          } else {
            hi = mid
          }
        }
        const cand = 0.5 * (lo + hi)
        const sol = evalG(cand)
        if (sol && Math.abs(sol.g) < 1e-3 && sol.uCenter > 1e-3) {
          // Verify the tangent point on fPlane actually lies within fPlane's span.
          const planeSpan = faceMaxSpanAlong(fPlane, A, xDir)
          if (sol.uCenter <= planeSpan + 0.5) {
            sRoot = cand
            break
          }
        }
      }
    }
    prevS = curS
    prev = cur
  }
  if (sRoot === null) return null

  const sol = evalG(sRoot)
  if (!sol) return null
  const uCenter = sol.uCenter
  const vCenter = r
  const pPlane: [number, number] = [uCenter, 0]
  const pSpline: [number, number] = sol.pt

  // Compute exact arc midpoint on circle centered at (uCenter, r) facing the corner (0, 0).
  const a0 = Math.atan2(pPlane[1] - vCenter, pPlane[0] - uCenter)
  const a1 = Math.atan2(pSpline[1] - vCenter, pSpline[0] - uCenter)
  let dAng = a1 - a0
  while (dAng > Math.PI) dAng -= 2 * Math.PI
  while (dAng < -Math.PI) dAng += 2 * Math.PI
  const aMid = a0 + 0.5 * dAng
  const pMid: [number, number] = [uCenter + r * Math.cos(aMid), vCenter + r * Math.sin(aMid)]

  // Build the cross-section plane whose local X = xDir, Y = yDir, Z = xDir × yDir.
  // Extruding along plane.normal must march from A toward B (+axis).
  const crossZ = xDir.cross(yDir)
  const flipZ = crossZ.dot(axis) < 0
  const planeX = xDir
  const sectionPlane = new Plane(A, planeX, axis)
  const toPlanePt = (uv: [number, number]): [number, number, number] => [uv[0], flipZ ? -uv[1] : uv[1], 0]

  const epsBack = Math.min(0.15, Math.max(0.03, r * 0.005))
  const backSteps = 16

  const buildTool = (eps: number): Part | null => {
    try {
      const bPts: [number, number, number][] = []
      for (let k = 0; k <= backSteps; k += 1) {
        const s = sRoot! * (1 - k / backSteps)
        const ev = evalCurve(Math.max(1e-4, s))
        if (!ev) continue
        bPts.push(toPlanePt([ev.pt[0] - eps * ev.n[0], ev.pt[1] - eps * ev.n[1]]))
      }
      if (bPts.length < 3) return null
      const cIn = toPlanePt([-eps, -eps])
      const plIn = toPlanePt([uCenter, -eps])
      const wEdges: Edge[] = [
        ThreePointArc(toPlanePt(pPlane), toPlanePt(pMid), toPlanePt(pSpline)),
        Line(toPlanePt(pSpline), bPts[0]!),
        Spline(...bPts, { closed: false }),
        Line(bPts[bPts.length - 1]!, cIn),
        Line(cIn, plIn),
        Line(plIn, toPlanePt(pPlane)),
      ]
      const wire = ops.makeWireRaw(wEdges)
      return ops.makeSketchFromWires([wire], Plane.XY).on(sectionPlane).extrude(L) as Part
    } catch (err) {
      if (!(err instanceof ModelingError) || _isCrash(err)) throw _crashOf(err)
      return null
    }
  }

  // Conservative upper bound on the spandrel volume: bounding box of (0..uCenter, 0..pSpline[1]) × L.
  const maxArea = Math.max(uCenter * Math.max(pSpline[1], r), 0.5 * r * r)
  const maxVol = maxArea * L

  return {
    mode: 'fuse',
    tools: [() => buildTool(epsBack), () => buildTool(0.05), () => buildTool(0.2)],
    maxVol,
  }
}

function isConvexCornerConcavePair(eA: Edge, eB: Edge, v: Vector): boolean {
  const fsA = [...eA.faces()]
  const fsB = [...eB.faces()]
  if (fsA.length !== 2 || fsB.length !== 2) return false
  const fBase = fsA.find((fa) => fsB.some((fb) => fb._f === fa._f))
  if (!fBase) return false
  const fWallA = fsA.find((f) => f._f !== fBase._f)!
  const fWallB = fsB.find((f) => f._f !== fBase._f)!
  if (fWallA._f === fWallB._f) return false
  const nBase = fBase.normalAt(v).normalized()
  const nWallA = fWallA.normalAt(v).normalized()
  const nWallB = fWallB.normalAt(v).normalized()
  if (Math.abs(nWallA.dot(nBase)) > 0.1 || Math.abs(nWallB.dot(nBase)) > 0.1) return false
  const otherA = eA.start.sub(v).length > eA.end.sub(v).length ? eA.start : eA.end
  const otherB = eB.start.sub(v).length > eB.end.sub(v).length ? eB.start : eB.end
  const dirA = otherA.sub(v).normalized()
  const dirB = otherB.sub(v).normalized()
  return nWallA.dot(dirB) < -1e-3 && nWallB.dot(dirA) < -1e-3
}

/**
 * Apply Kernos Forge Tier-1 rolling-ball fillets to all eligible straight edges
 * in `sel` (after rounding any non-eligible edges natively if present).
 * Returns `null` if any edge cannot be cleanly built into a strictly valid
 * solid within its theoretical spandrel volume bound.
 */
/**
 * General lofted rolling-ball fillet cutter for a smooth open convex curved (`bspline`)
 * edge between any two surfaces (e.g. plane ∩ cone, cylinder ∩ cone).
 */
function buildCurvedEdgeFillet(
  part: Part,
  ops: ForgeOps,
  edge: Edge,
  r: number,
  sel: readonly Edge[],
): ForgeFilletOp | null {
  if ((edge.geomType !== 'bspline' && edge.geomType !== 'line') || !(r > 1e-6)) return null
  const L = edge.length
  if (!(L > 1e-4)) return null
  const pStart = edge.start
  const pEnd = edge.end
  if (pStart.distanceTo(pEnd) <= 1e-3) return null
  const faces = [...edge.faces()]
  if (faces.length !== 2) return null
  const [f1, f2] = faces
  if (edge.convexity !== 'convex') return null

  // Verify convexity at the midpoint: rolling-ball center must lie inside the solid.
  const pMid = edge.pointAt(0.5)
  const n1Mid = f1.normalAt(pMid).normalized()
  const n2Mid = f2.normalAt(pMid).normalized()
  const dotMid = n1Mid.dot(n2Mid)
  if (!(1 + dotMid > 0.05) || !(1 - dotMid > 1e-4)) return null
  const aMid = -r / (1 + dotMid)
  const cMid = pMid.add(n1Mid.mul(aMid)).add(n2Mid.mul(aMid))
  try {
    if (part.classify(cMid)[0] !== 'inside') return null
  } catch {
    return null
  }

  const touchesSelected = (pt: Vector): boolean =>
    sel.some((other) => !other.equals(edge) && (other.start.distanceTo(pt) < 0.05 || other.end.distanceTo(pt) < 0.05))
  const defaultExt = Math.min(0.5 * r, 0.1 * L)
  const extStart = touchesSelected(pStart) ? defaultExt : 0
  const extEnd = touchesSelected(pEnd) ? defaultExt : 0

  const makeCutter = (eStart: number, eEnd: number, nudge = 0): Part | null => {
    try {
      const N = 9
      const pad = Math.min(0.4, r * 0.4)
      const wires: Wire[] = []
      for (let k = 0; k < N; k++) {
        const t = k / (N - 1)
        let p = edge.pointAt(t)
        const tan = edge.tangentAt(t).normalized()
        const n1 = f1.normalAt(p).normalized()
        const n2 = f2.normalAt(p).normalized()
        if (k === 0 && eStart > 0) p = p.sub(tan.mul(eStart))
        if (k === N - 1 && eEnd > 0) p = p.add(tan.mul(eEnd))
        const dot = n1.dot(n2)
        if (!(1 + dot > 0.05) || !(1 - dot > 1e-4)) return null
        const a = -r / (1 + dot)
        const bis = n1.add(n2).normalized()
        const c = p.add(n1.mul(a)).add(n2.mul(a)).add(bis.mul(-nudge))
        const t1 = c.add(n1.mul(r))
        const t2 = c.add(n2.mul(r))
        const arcMid = c.add(bis.mul(r))
        const back1 = t1.add(n1.mul(pad))
        const back2 = t2.add(n2.mul(pad))
        const corner = p.add(bis.mul(pad * 1.4))
        wires.push(
          ops.makeWireRaw([
            ThreePointArc(t1, arcMid, t2),
            Line(t2, back2),
            Line(back2, corner),
            Line(corner, back1),
            Line(back1, t1),
          ]),
        )
      }
      // Smooth NURBS loft only — never fall back to faceted ruled strips.
      const solid = loft(wires)
      return 'volume' in solid ? (solid as Part) : null
    } catch (err) {
      if (err instanceof RangeError) return null
      if (!(err instanceof ModelingError) || _isCrash(err)) throw _crashOf(err)
      return null
    }
  }

  const tools: Array<() => Part | null> =
    extStart > 0 || extEnd > 0
      ? [
          () => makeCutter(extStart, extEnd, 0),
          () => makeCutter(0, 0, 0),
          () => makeCutter(extStart, extEnd, 0.005),
          () => makeCutter(0, 0, 0.005),
        ]
      : [() => makeCutter(0, 0, 0), () => makeCutter(0, 0, 0.005)]
  return { mode: 'cut', tools, maxVol: L * r * r * 1.5 }
}

export function applyForgeFillets(
  part: Part,
  ops: ForgeOps,
  sel: readonly Edge[],
  radii: readonly number[],
  fullness: number,
  continuity: ForgeContinuity = null,
): Part | null {
  if (_inOverflowingChain) return null
  // Mixed convex+concave 3-way corners cannot be built with independent per-edge Forge cutters
  // (they chop a staircase across the corner). Sequence concave corner edges first, then roll
  // the convex rim + newly created smooth bridge arc in Pass 2.
  const mixedTwoPass = applyMixedCornerTwoPassFillet(part, sel, radii, continuity, fullness)
  if (mixedTwoPass.attempted) {
    return mixedTwoPass.result
  }
  const isCustomProfile = (continuity !== null && continuity !== 'G1') || Math.abs(fullness - 1.0) > 1e-3
  const forgeOps: ForgeFilletOp[] = []
  const claimed = new Set<number>()
  if (!isCustomProfile) {
    for (let i = 0; i < sel.length; i++) {
      if (claimed.has(i)) continue
      for (let j = i + 1; j < sel.length; j++) {
        if (claimed.has(j)) continue
        if (Math.abs(radii[i] - radii[j]) > 1e-6 * Math.max(1, radii[i])) continue
        const pairOp = buildFaceConsumingPairFillet(part, ops, sel, i, j, radii[i])
        if (pairOp !== null) {
          forgeOps.push(pairOp)
          claimed.add(i)
          claimed.add(j)
          break
        }
      }
    }
  }
  for (let i = 0; i < sel.length; i++) {
    if (claimed.has(i)) continue
    const cylTab = buildCylinderTabEnvelopeFillet(part, ops, sel, radii, claimed, i, continuity, fullness)
    if (cylTab !== null) {
      forgeOps.push(cylTab.op)
      for (const idx of cylTab.indices) claimed.add(idx)
    }
  }
  // Apply straight-edge cutters before curved/revolved corner cutters so tangent-meeting
  // straight fillets are always in place first — avoids order-dependent check(2) retries
  // that can add ~900ms when curved corners run before adjacent straight edges.
  for (let i = 0; i < sel.length; i++) {
    if (claimed.has(i)) continue
    const built = buildStraightEdgeFillet(part, ops, sel, i, radii[i], continuity, fullness)
    if (built !== null) {
      forgeOps.push(built)
      claimed.add(i)
    }
  }
  const mergedCoCirc = buildMergedCoCircularFillets(ops, sel, radii, claimed, continuity, fullness)
  for (const m of mergedCoCirc) {
    forgeOps.push(m.op)
    for (const idx of m.indices) claimed.add(idx)
  }
  for (let i = 0; i < sel.length; i++) {
    if (claimed.has(i)) continue
    const built =
      (isCustomProfile ? null : buildPlaneExtrudedCurveFillet(part, ops, sel[i], radii[i])) ??
      buildCircularEdgeFillet(ops, sel[i], radii[i], sel, continuity, fullness)
    if (built !== null) {
      forgeOps.push(built)
      claimed.add(i)
    }
  }
  if (forgeOps.length === 0) {
    const chainRes = applyOverflowingConcavePlanarChain(part, ops, sel, radii, fullness)
    if (chainRes !== null) return chainRes
    // Group selected edges into connected components by shared endpoints so components
    // that SMLib fillets natively keep exact native fillets while only failing components
    // fall back to Forge's rolling-ball curved-edge cutter.
    const comps: number[][] = []
    const visited = new Set<number>()
    for (let i = 0; i < sel.length; i++) {
      if (visited.has(i)) continue
      const comp: number[] = []
      const queue = [i]
      visited.add(i)
      while (queue.length > 0) {
        const u = queue.shift()!
        comp.push(u)
        const eu = sel[u]
        for (let v = 0; v < sel.length; v++) {
          if (visited.has(v)) continue
          const ev = sel[v]
          if (
            eu.start.distanceTo(ev.start) < 0.05 ||
            eu.start.distanceTo(ev.end) < 0.05 ||
            eu.end.distanceTo(ev.start) < 0.05 ||
            eu.end.distanceTo(ev.end) < 0.05
          ) {
            visited.add(v)
            queue.push(v)
          }
        }
      }
      comps.push(comp)
    }
    const failingIndices: number[] = []
    if (comps.length > 1) {
      // Probe each component natively (with _inOverflowingChain guard to avoid recursion).
      _inOverflowingChain = true
      try {
        for (const comp of comps) {
          try {
            part.fillet(
              comp.map((idx) => sel[idx]),
              comp.map((idx) => radii[idx]),
              { propagate: false, fullness },
            )
          } catch {
            failingIndices.push(...comp)
          }
        }
      } finally {
        _inOverflowingChain = false
      }
    }
    const forgeTargets = failingIndices.length > 0 ? failingIndices : sel.map((_, i) => i)
    for (const i of forgeTargets) {
      const curvedOp = buildCurvedEdgeFillet(part, ops, sel[i], radii[i], sel)
      if (curvedOp !== null) {
        forgeOps.push(curvedOp)
        claimed.add(i)
      }
    }
    if (forgeOps.length === 0) return null
  }

  const restIndices = sel.map((_, i) => i).filter((i) => !claimed.has(i))
  let cur: Part
  if (restIndices.length > 0) {
    try {
      cur = part.fillet(
        restIndices.map((i) => sel[i]),
        restIndices.map((i) => radii[i]),
        { propagate: false, fullness },
      )
    } catch {
      // If native fillet on `restIndices` failed, peel edges bordering `claimed` into
      // Forge's rolling-ball cutter (Hop 1: any edge sharing a vertex with an initially
      // claimed Forge edge; Hop 2+: any edge smoothly tangent to a peeled edge) and retry
      // native fillet on the remaining edges.
      const touchesSet = (idx: number, set: ReadonlySet<number>, requireTangent: boolean): boolean => {
        const e = sel[idx]
        const ends = [
          { p: e.start, t: e.tangentAt(0).normalized() },
          { p: e.end, t: e.tangentAt(1).normalized() },
        ]
        for (const ci of set) {
          const ce = sel[ci]
          const cEnds = [
            { p: ce.start, t: ce.tangentAt(0).normalized() },
            { p: ce.end, t: ce.tangentAt(1).normalized() },
          ]
          for (const a of ends) {
            for (const b of cEnds) {
              if (a.p.distanceTo(b.p) < 0.05) {
                if (!requireTangent || Math.abs(a.t.dot(b.t)) > 0.985) return true
              }
            }
          }
        }
        return false
      }
      const peeled: number[] = []
      let remaining: number[] = [...restIndices]
      let frontier = new Set<number>(claimed)
      let firstHop = true
      while (frontier.size > 0) {
        const nextFrontier = new Set<number>()
        const nextRemaining: number[] = []
        for (const idx of remaining) {
          if (touchesSet(idx, frontier, !firstHop)) {
            const curvedOp = buildCurvedEdgeFillet(part, ops, sel[idx], radii[idx], sel)
            if (curvedOp !== null) {
              forgeOps.push(curvedOp)
              claimed.add(idx)
              peeled.push(idx)
              nextFrontier.add(idx)
              continue
            }
          }
          nextRemaining.push(idx)
        }
        remaining = nextRemaining
        frontier = nextFrontier
        firstHop = false
      }
      let recovered: Part | null = null
      if (peeled.length > 0) {
        if (remaining.length === 0) {
          recovered = part
        } else {
          try {
            recovered = part.fillet(
              remaining.map((i) => sel[i]),
              remaining.map((i) => radii[i]),
              { propagate: false, fullness },
            )
          } catch {
            recovered = null
          }
        }
      }
      if (recovered === null) {
        return applyOverflowingConcavePlanarChain(part, ops, sel, radii, fullness)
      }
      cur = recovered
    }
  } else {
    // Shapes are immutable values: reuse `part` directly so cached strict-validity
    // and mass properties survive across repeated preview frames without re-checking.
    cur = part
  }

  // Fast-path Forge op loop:
  // - Uses `_shapeProblem() === null` (~0.02ms) on intermediate steps instead of `isValid()`
  //   (~20ms numerical `_props(1e-4)` integration per step), preserving SMLib's zero-integration
  //   chain-of-Booleans fast path.
  // - Runs each cutter sequentially so SMLib's per-tool `_unionOrCutProblem` catches any silent
  //   coplanar/overlapping no-op and retries the perturbed backup cutter (multi-tool `cut(batch)`
  //   hides individual no-op cuts whenever other tools in the batch remove volume).
  // - In commit mode, runs full `isValid()` + `check(2)` once on the final solid (re-running
  //   with `strictPerStep = true` automatically if the final solid is not strictly clean).
  const isShapeSound = (p: Part): boolean => {
    const fn = (p as unknown as { _shapeProblem?: () => string | null })._shapeProblem
    return typeof fn === 'function' ? fn.call(p) === null : p.isValid()
  }
  const isBenignCheckProblem = (msg: string): boolean => /bInsideOut bit values don't match/i.test(msg)

  const runOpLoop = (strictPerStep: boolean): { part: Part; clean: boolean } | null => {
    let state = cur
    let lastOpClean = true
    let inputStrictCached: boolean | null = null
    const isInputStrict = (): boolean => {
      if (inputStrictCached === null) inputStrictCached = cur.isValid({ strict: true })
      return inputStrictCached
    }
    const propAcc = _forgePreviewMode ? 1e-2 : strictPerStep ? 1e-6 : 1e-4
    let curVol = cachedPartVolume(state, propAcc)
    let curSolids = [...state.solids()].length

    for (let opIdx = 0; opIdx < forgeOps.length; opIdx++) {
      const op = forgeOps[opIdx]
      const isLastOp = opIdx === forgeOps.length - 1
      const checkStrictHere = !_forgePreviewMode && (strictPerStep || isLastOp)
      const checkFullValidHere = strictPerStep || (isLastOp && !_forgePreviewMode)
      const before = curVol
      const beforeSolids = curSolids
      let after: Part | null = null
      let afterVolAccepted = before
      let fallbackValid: Part | null = null
      let fallbackVol = before
      let fallbackOnlyPoleNotice = false
      for (const makeTool of op.tools) {
        const tool = makeTool()
        if (!tool) continue
        try {
          const candidate =
            op.mode === 'cut'
              ? state.cut(tool)
              : op.mode === 'intersect'
                ? state.intersect(tool)
                : state.fuse(tool)
          const isRemoving = op.mode === 'cut' || op.mode === 'intersect'
          if (isRemoving && [...candidate.faces()].length === 0) break
          if (checkFullValidHere ? !candidate.isValid() : !isShapeSound(candidate)) continue
          if ([...candidate.solids()].length !== beforeSolids) continue
          const afterVol = Number(candidate._props(propAcc).volume)
          if (isRemoving && !(afterVol > 1e-4)) continue
          const delta = isRemoving ? before - afterVol : afterVol - before
          const minDelta = op.minVol ?? 1e-7
          if (!(delta > minDelta && delta <= op.maxVol * 1.05 + 1e-4 * before)) continue
          if (!checkStrictHere) {
            after = candidate
            afterVolAccepted = afterVol
            break
          }
          // Single check(2) pass instead of running isValid({ strict: true }) + check().
          const problems = candidate.check(2)
          const isStrict = problems.length === 0
          const isBenignOnly = !isStrict && problems.every((p) => isBenignCheckProblem(p.message))
          if (isStrict || isBenignOnly || !isInputStrict()) {
            after = candidate
            afterVolAccepted = afterVol
            lastOpClean = true
            break
          }
          if (fallbackValid === null) {
            const hasBadLoop = problems.some((p) => /bad orientation|zero area/i.test(p.message))
            if (!hasBadLoop) {
              fallbackValid = candidate
              fallbackVol = afterVol
              fallbackOnlyPoleNotice = problems.every(
                (p) => isBenignCheckProblem(p.message) || /Internal Coincident ControlPoints/i.test(p.message),
              )
            }
          }
        } catch (err) {
          if (!(err instanceof ModelingError) || _isCrash(err)) throw _crashOf(err)
        }
      }
      if (after === null && fallbackValid !== null) {
        after = fallbackValid
        afterVolAccepted = fallbackVol
        if (checkStrictHere && !fallbackOnlyPoleNotice) lastOpClean = false
      }
      if (after === null && op.mode === 'fuse' && op.rawFuseClip) {
        for (const makeRaw of op.rawFuseClip.tools) {
          const raw = makeRaw()
          if (!raw) continue
          try {
            const fused = state.fuse(raw)
            const candidate = trimConcaveByLedgeWalls(ops, fused, op.rawFuseClip.faces, sel)
            if (!candidate) continue
            if (checkFullValidHere ? !candidate.isValid() : !isShapeSound(candidate)) continue
            if ([...candidate.solids()].length !== beforeSolids) continue
            const afterVol = Number(candidate._props(propAcc).volume)
            const delta = afterVol - before
            if (!(delta > 1e-7 && delta <= op.maxVol * 1.05 + 1e-4 * before)) continue
            if (!checkStrictHere) {
              after = candidate
              afterVolAccepted = afterVol
              break
            }
            const problems = candidate.check(2)
            const isStrict = problems.length === 0
            const isBenignOnly =
              !isStrict && problems.every((p) => /bInsideOut bit values don't match/i.test(p.message))
            if (isStrict || isBenignOnly || !isInputStrict()) {
              after = candidate
              afterVolAccepted = afterVol
              break
            }
            if (fallbackValid === null) {
              const hasBadLoop = problems.some((p) => /bad orientation|zero area/i.test(p.message))
              if (!hasBadLoop) {
                fallbackValid = candidate
                fallbackVol = afterVol
              }
            }
          } catch (err) {
            if (!(err instanceof ModelingError) || _isCrash(err)) throw _crashOf(err)
          }
        }
        if (after === null && fallbackValid !== null) {
          after = fallbackValid
          afterVolAccepted = fallbackVol
          if (checkStrictHere) lastOpClean = false
        }
      }
      if (after === null) return null
      state = after
      curVol = afterVolAccepted
      curSolids = beforeSolids
    }
    return { part: state, clean: lastOpClean }
  }

  let res = runOpLoop(false)
  if ((!res || !res.clean) && !_forgePreviewMode && forgeOps.length > 1) {
    const strictRes = runOpLoop(true)
    if (strictRes && (strictRes.clean || !res)) res = strictRes
  }
  if (res === null) return null
  cur = res.part
  markForgeUsed()
  return cur
}
