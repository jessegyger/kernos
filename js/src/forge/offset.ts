// Kernos Forge — Exact analytical sharp solid offset engine.
// Handles solids where SMLib's native `offset_brep(..., extended_offset=true)` fails
// (such as convex spherical dome faces meeting chamfered planes, or small concave
// fillets whose radius is smaller than the offset distance) while preserving crisp
// sharp edges matching the parent solid (zero unwanted edge fillets).

import { _isCrash } from '../kernel.ts'
import { Plane, Vector } from '../geometry.ts'
import { Box, Cone, Cylinder, Sphere } from '../parts.ts'
import type { Face, Part } from '../shapes.ts'
import { markForgeUsed } from './fillet.ts'

export interface ForgeOffsetOps {
  /** Runs SMLib's native sharp offset without re-entering Forge. */
  nativeSharpOffset(part: Part, distance: number): Part | null
}

function planeFromNormal(
  origin: [number, number, number],
  normal: [number, number, number],
): Plane {
  const ref: [number, number, number] = Math.abs(normal[2]) < 0.9 ? [0, 0, 1] : [1, 0, 0]
  const ux = ref[1] * normal[2] - ref[2] * normal[1]
  const uy = ref[2] * normal[0] - ref[0] * normal[2]
  const uz = ref[0] * normal[1] - ref[1] * normal[0]
  const ul = Math.hypot(ux, uy, uz)
  return new Plane(origin, [ux / ul, uy / ul, uz / ul], normal)
}

function isConcaveCurvedFace(face: Face): { concave: boolean; radius: number } | null {
  const g = face.geomType
  if (g !== 'sphere' && g !== 'cylinder') return null
  let r: number
  let ax: { origin: Vector; direction: Vector } | null
  try {
    r = face.radius
    ax = face.axis
  } catch {
    return null
  }
  if (!Number.isFinite(r) || r <= 0 || !ax?.origin) return null
  try {
    const pt = face.interiorPoint()
    const n = face.normalAt(pt)
    if (g === 'sphere') {
      const vx = pt.x - ax.origin.x
      const vy = pt.y - ax.origin.y
      const vz = pt.z - ax.origin.z
      const dot = vx * n.x + vy * n.y + vz * n.z
      return { concave: dot < 0, radius: r }
    }
    const d = ax.direction
    const rx = pt.x - ax.origin.x
    const ry = pt.y - ax.origin.y
    const rz = pt.z - ax.origin.z
    const proj = rx * d.x + ry * d.y + rz * d.z
    const radX = rx - d.x * proj
    const radY = ry - d.y * proj
    const radZ = rz - d.z * proj
    const dot = radX * n.x + radY * n.y + radZ * n.z
    return { concave: dot < 0, radius: r }
  } catch {
    return null
  }
}

function validateSharpOffset(
  original: Part,
  candidate: Part,
  distance: number,
  skipFaces: ReadonlySet<Face>,
): boolean {
  try {
    if (!candidate.isValid()) return false
    const solids = [...candidate.solids()]
    if (solids.length !== 1) return false
    if (!Number.isFinite(candidate.volume) || !(candidate.volume > original.volume)) return false

    // Verify candidate strictly encloses every non-collapsed face of `original`
    // pushed outward along its normal by at least 85% of `distance`.
    for (const f of original.faces()) {
      if (skipFaces.has(f)) continue
      const pt = f.interiorPoint()
      const n = f.normalAt(pt)
      const pushed: [number, number, number] = [
        pt.x + n.x * distance * 0.85,
        pt.y + n.y * distance * 0.85,
        pt.z + n.z * distance * 0.85,
      ]
      if (!candidate.contains(pushed, 1e-3)) return false
    }
    return true
  } catch (e) {
    if (_isCrash(e)) throw e
    return false
  }
}

function restoreDroppedSupportingPlanes(
  sharpTool: Part,
  originalPlanarFaces: readonly Face[],
  toolSamples: readonly [number, number, number][],
  distance: number,
  big: number,
): Part | null {
  let current = sharpTool
  const currentPlanes = [...current.faces()]
    .filter((f) => f.isPlanar)
    .map((f) => ({ c: f.center(), n: f.normalAt() }))

  for (const pf of originalPlanarFaces) {
    const p = pf.center()
    const n = pf.normalAt(p)
    const targetPt: [number, number, number] = [
      p.x + n.x * distance,
      p.y + n.y * distance,
      p.z + n.z * distance,
    ]
    const alreadyPresent = currentPlanes.some((hp) => {
      const dot = hp.n.x * n.x + hp.n.y * n.y + hp.n.z * n.z
      if (dot < 0.999) return false
      const dist = Math.abs(
        (hp.c.x - targetPt[0]) * n.x +
          (hp.c.y - targetPt[1]) * n.y +
          (hp.c.z - targetPt[2]) * n.z,
      )
      return dist < 1e-2
    })
    if (alreadyPresent) continue

    // Only restore via half-space cut if every vertex of the original solid lies behind this plane
    // (guarantees a non-convex wing beyond the plane is never accidentally sliced).
    const isGlobalSupport = toolSamples.every(
      (q) => (q[0] - p.x) * n.x + (q[1] - p.y) * n.y + (q[2] - p.z) * n.z <= 1e-2,
    )
    if (!isGlobalSupport) return null
    const pl = planeFromNormal(targetPt, [n.x, n.y, n.z])
    const halfCut = Box(big, big, big, { align: ['center', 'center', 'min'] }).on(pl)
    current = current.cut(halfCut)
  }
  return current
}

/**
 * Trim `sharpTool` with an enlarged convex primitive `prim` using the exact set-theory identity:
 *   A = (A ∩ B) ∪ solids(A \ B)
 * Discards ONLY the single disconnected corner/wall-tip component of (A \ B) at `probe`,
 * preserving every other part of `sharpTool` that extends outside `prim`.
 */
function trimLocalExcessByPrimitive(
  sharpTool: Part,
  prim: Part,
  probe: [number, number, number],
): Part | null {
  const excess = sharpTool.cut(prim)
  const comps = [...excess.solids()]
  if (comps.length === 0) return sharpTool

  let tipIdx = comps.findIndex((c) => {
    try {
      return c.contains(probe, 0.05)
    } catch {
      return false
    }
  })
  if (tipIdx < 0) {
    let bestDist = Infinity
    for (let i = 0; i < comps.length; i++) {
      const b = comps[i].bbox()
      const cx = Math.max(b.min.x, Math.min(probe[0], b.max.x))
      const cy = Math.max(b.min.y, Math.min(probe[1], b.max.y))
      const cz = Math.max(b.min.z, Math.min(probe[2], b.max.z))
      const dist = Math.hypot(cx - probe[0], cy - probe[1], cz - probe[2])
      if (dist < bestDist) {
        bestDist = dist
        tipIdx = i
      }
    }
  }
  if (tipIdx < 0) return null

  // Safety guard: never discard a component that constitutes the main body itself.
  const tipVol = comps[tipIdx].volume
  if (!Number.isFinite(tipVol) || tipVol >= sharpTool.volume * 0.5) return null

  const kept = comps.filter((c, i) => {
    if (i === tipIdx) return false
    try {
      return c.isValid() && Number.isFinite(c.volume) && c.volume > 1e-4
    } catch {
      return false
    }
  })
  const inside = sharpTool.intersect(prim)
  if (!inside.isValid() || [...inside.faces()].length === 0) return null
  return kept.length > 0 ? inside.fuse(kept) : inside
}

/**
 * Build the local support envelope for a convex spherical face: the enlarged sphere `R = r + d`
 * fused with a wide-flange outward-flaring cone starting just behind the dome's rim angle.
 * Because the flange flares rapidly behind the dome rim, it completely swallows the rest of the
 * solid (opposite walls, top, neighboring domes) while leaving ONLY the local dome corner outside `R`.
 */
function buildSphereDomeEnvelope(
  sc: [number, number, number],
  dir: [number, number, number],
  r: number,
  distance: number,
  domeAngle: number,
  big: number,
): Part {
  const [dx, dy, dz] = dir
  const R = r + distance
  const ref: [number, number, number] = Math.abs(dz) < 0.9 ? [0, 0, 1] : [1, 0, 0]
  let zx = ref[1] * dz - ref[2] * dy
  let zy = ref[2] * dx - ref[0] * dz
  let zz = ref[0] * dy - ref[1] * dx
  const zl = Math.hypot(zx, zy, zz)
  zx /= zl
  zy /= zl
  zz /= zl
  const spherePlane = new Plane(sc, [-dx, -dy, -dz], [zx, zy, zz])
  const sph = Sphere(R).on(spherePlane)

  const padAngle = Math.atan2(distance * 1.5, r) + (4.5 * Math.PI) / 180
  const theta0 = Math.min(
    Math.max(domeAngle + padAngle, (10 * Math.PI) / 180),
    (78 * Math.PI) / 180,
  )
  const a0 = R * Math.cos(theta0)
  const r0 = R * Math.sin(theta0)
  const flare = Math.max(Math.cos(theta0) / Math.sin(theta0), 12.0)
  const r1 = r0 + big * flare
  const conePlane = planeFromNormal(
    [sc[0] + dx * a0, sc[1] + dy * a0, sc[2] + dz * a0],
    [-dx, -dy, -dz],
  )
  const cone = Cone(r0, r1, big, { align: ['center', 'center', 'min'] }).on(conePlane)
  return sph.fuse(cone)
}

/**
 * Exact analytical sharp outward offset fallback for `Part.offset(d, { corners: 'sharp' })`.
 * Returns `null` if no exact sharp reconstruction succeeds so the caller can throw or fall back.
 */
export function applyForgeSharpOffset(
  tool: Part,
  distance: number,
  ops: ForgeOffsetOps,
): Part | null {
  if (!(distance > 0)) return null
  try {
    const allFaces = [...tool.faces()]
    if (allFaces.length === 0) return null

    // Classify curved faces: collapsing concave blends vs convex analytic spheres/cylinders.
    const collapsingConcave: Face[] = []
    const convexSpheres: {
      face: Face
      r: number
      sc: [number, number, number]
      dir: [number, number, number]
      domeAngle: number
    }[] = []
    const convexCylinders: {
      face: Face
      r: number
      origin: [number, number, number]
      axisDir: [number, number, number]
      outDir: [number, number, number]
      midPt: [number, number, number]
    }[] = []

    for (const f of allFaces) {
      const info = isConcaveCurvedFace(f)
      if (!info) continue
      if (info.concave) {
        if (info.radius <= distance + 1e-3) {
          collapsingConcave.push(f)
        }
        continue
      }
      if (f.geomType === 'sphere') {
        const ax = f.axis
        const sc: [number, number, number] = [ax.origin.x, ax.origin.y, ax.origin.z]
        // Compute symmetric dome cone axis from the bounding box of rim unit directions around `sc`
        const unitPts: [number, number, number][] = []
        let uMinX = Infinity
        let uMaxX = -Infinity
        let uMinY = Infinity
        let uMaxY = -Infinity
        let uMinZ = Infinity
        let uMaxZ = -Infinity
        for (const e of f.edges()) {
          for (const t of [0, 0.25, 0.5, 0.75, 1]) {
            const p = e.pointAt(t)
            const vx = p.x - sc[0]
            const vy = p.y - sc[1]
            const vz = p.z - sc[2]
            const vl = Math.hypot(vx, vy, vz)
            if (vl > 1e-6) {
              const ux = vx / vl
              const uy = vy / vl
              const uz = vz / vl
              unitPts.push([ux, uy, uz])
              if (ux < uMinX) uMinX = ux
              if (ux > uMaxX) uMaxX = ux
              if (uy < uMinY) uMinY = uy
              if (uy > uMaxY) uMaxY = uy
              if (uz < uMinZ) uMinZ = uz
              if (uz > uMaxZ) uMaxZ = uz
            }
          }
        }
        let dx = 0.5 * (uMinX + uMaxX)
        let dy = 0.5 * (uMinY + uMaxY)
        let dz = 0.5 * (uMinZ + uMaxZ)
        const dl = Math.hypot(dx, dy, dz)
        if (unitPts.length > 0 && dl > 1e-6) {
          dx /= dl
          dy /= dl
          dz /= dl
          let minCos = 1
          for (const [ux, uy, uz] of unitPts) {
            const c = ux * dx + uy * dy + uz * dz
            if (c < minCos) minCos = c
          }
          const domeAngle = Math.acos(Math.max(-1, Math.min(1, minCos)))
          convexSpheres.push({ face: f, r: info.radius, sc, dir: [dx, dy, dz], domeAngle })
        }
      } else if (f.geomType === 'cylinder') {
        const ax = f.axis
        const pt = f.interiorPoint()
        const n = f.normalAt(pt)
        const nl = Math.hypot(n.x, n.y, n.z)
        if (nl > 1e-6) {
          convexCylinders.push({
            face: f,
            r: info.radius,
            origin: [ax.origin.x, ax.origin.y, ax.origin.z],
            axisDir: [ax.direction.x, ax.direction.y, ax.direction.z],
            outDir: [n.x / nl, n.y / nl, n.z / nl],
            midPt: [pt.x, pt.y, pt.z],
          })
        }
      }
    }

    const collapsingSet = new Set<Face>(collapsingConcave)

    // Strategy 1: Remove only collapsing concave blends (r <= d) that mathematically vanish
    // into crisp inner corners under outward offset by `distance`, then run native sharp offset.
    if (collapsingConcave.length > 0 && collapsingConcave.length < allFaces.length) {
      try {
        const healed = tool.removeFaces(collapsingConcave)
        if (healed.isValid() && [...healed.faces()].length > 0) {
          const sharp = ops.nativeSharpOffset(healed, distance)
          if (sharp && validateSharpOffset(tool, sharp, distance, collapsingSet)) {
            markForgeUsed()
            return sharp
          }
        }
      } catch (e) {
        if (_isCrash(e)) throw e
      }
    }

    const planarFaces = allFaces.filter((f) => f.isPlanar)
    const toolSamples: [number, number, number][] = []
    for (const e of tool.edges()) {
      const p0 = e.pointAt(0)
      const p1 = e.pointAt(1)
      toolSamples.push([p0.x, p0.y, p0.z], [p1.x, p1.y, p1.z])
    }
    if (toolSamples.length === 0) return null

    const tb = tool.bbox()
    const big =
      Math.max(tb.max.x - tb.min.x, tb.max.y - tb.min.y, tb.max.z - tb.min.z) * 3 +
      distance * 10

    // Strategy 2: Remove convex spherical faces (plus any collapsing concave blends),
    // sharp-offset the healed solid, restore any dropped global supporting planes,
    // and re-trim each sphere locally at radius `r + distance` via exact set-theory decomposition.
    if (convexSpheres.length > 0 && convexSpheres.length + collapsingConcave.length < allFaces.length) {
      try {
        const toRemove = [...convexSpheres.map((s) => s.face), ...collapsingConcave]
        const healed = tool.removeFaces(toRemove)
        if (healed.isValid() && [...healed.faces()].length > 0) {
          let sharpTool = ops.nativeSharpOffset(healed, distance)
          if (sharpTool && sharpTool.isValid()) {
            sharpTool = restoreDroppedSupportingPlanes(
              sharpTool,
              planarFaces,
              toolSamples,
              distance,
              big,
            )
          }
          if (sharpTool) {
            let cur: Part = sharpTool
            let ok = true
            for (const s of convexSpheres) {
              const envelope = buildSphereDomeEnvelope(s.sc, s.dir, s.r, distance, s.domeAngle, big)
              const probe: [number, number, number] = [
                s.sc[0] + s.dir[0] * (s.r + distance + 0.05),
                s.sc[1] + s.dir[1] * (s.r + distance + 0.05),
                s.sc[2] + s.dir[2] * (s.r + distance + 0.05),
              ]
              const next = trimLocalExcessByPrimitive(cur, envelope, probe)
              if (!next) {
                ok = false
                break
              }
              cur = next
            }
            if (ok && validateSharpOffset(tool, cur, distance, collapsingSet)) {
              markForgeUsed()
              return cur
            }
          }
        }
      } catch (e) {
        if (_isCrash(e)) throw e
      }
    }

    // Strategy 3: Remove convex cylinders + spheres + collapsing concave blends, sharp-offset
    // the healed planar base, restore dropped global supporting planes, and re-trim each
    // enlarged cylinder (r + d) and sphere (r + d) via exact set-theory decomposition.
    if (
      convexCylinders.length > 0 &&
      convexCylinders.length + convexSpheres.length + collapsingConcave.length < allFaces.length
    ) {
      try {
        const toRemove = [
          ...convexCylinders.map((c) => c.face),
          ...convexSpheres.map((s) => s.face),
          ...collapsingConcave,
        ]
        const healed = tool.removeFaces(toRemove)
        if (healed.isValid() && [...healed.faces()].length > 0) {
          let sharpTool = ops.nativeSharpOffset(healed, distance)
          if (sharpTool && sharpTool.isValid()) {
            sharpTool = restoreDroppedSupportingPlanes(
              sharpTool,
              planarFaces,
              toolSamples,
              distance,
              big,
            )
          }
          if (sharpTool) {
            let cur: Part = sharpTool
            let ok = true
            for (const c of convexCylinders) {
              const cylPlane = planeFromNormal(c.origin, c.axisDir)
              const cyl = Cylinder(c.r + distance, big * 2, {
                align: ['center', 'center', 'center'],
              }).on(cylPlane)
              const probe: [number, number, number] = [
                c.midPt[0] + c.outDir[0] * (distance + 0.05),
                c.midPt[1] + c.outDir[1] * (distance + 0.05),
                c.midPt[2] + c.outDir[2] * (distance + 0.05),
              ]
              const next = trimLocalExcessByPrimitive(cur, cyl, probe)
              if (!next) {
                ok = false
                break
              }
              cur = next
            }
            if (ok) {
              for (const s of convexSpheres) {
                const envelope = buildSphereDomeEnvelope(
                  s.sc,
                  s.dir,
                  s.r,
                  distance,
                  s.domeAngle,
                  big,
                )
                const probe: [number, number, number] = [
                  s.sc[0] + s.dir[0] * (s.r + distance + 0.05),
                  s.sc[1] + s.dir[1] * (s.r + distance + 0.05),
                  s.sc[2] + s.dir[2] * (s.r + distance + 0.05),
                ]
                const next = trimLocalExcessByPrimitive(cur, envelope, probe)
                if (!next) {
                  ok = false
                  break
                }
                cur = next
              }
            }
            if (ok && validateSharpOffset(tool, cur, distance, collapsingSet)) {
              markForgeUsed()
              return cur
            }
          }
        }
      } catch (e) {
        if (_isCrash(e)) throw e
      }
    }

    return null
  } catch (e) {
    if (_isCrash(e)) throw e
    return null
  }
}
