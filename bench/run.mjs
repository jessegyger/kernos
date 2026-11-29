import {
  Axis,
  Box,
  Circle,
  Cylinder,
  Rectangle,
  Sketch,
  extrude,
  faceMeshes,
  loft,
} from '../js/dist/index.js';

function bench(name, fn, runs = 3) {
  // Warmup
  const first = fn();
  const times = [];
  let last = first;
  for (let i = 0; i < runs; i++) {
    const t0 = performance.now();
    last = fn();
    times.push(performance.now() - t0);
  }
  times.sort((a, b) => a - b);
  const median = times[Math.floor(times.length / 2)];
  return { name, median, min: times[0], max: times[times.length - 1], result: last };
}

function make84HoleRegion() {
  const outer = Rectangle(120, 80).wires()[0];
  const wires = [outer];
  // 12 x 7 = 84 circular holes (matching Speed_Test.gcad complexity)
  for (let row = 0; row < 7; row++) {
    for (let col = 0; col < 12; col++) {
      const cx = -50 + col * 9;
      const cy = -30 + row * 10;
      wires.push(Circle(3.2).translate([cx, cy, 0]).wires()[0]);
    }
  }
  return Sketch._fromWires(wires);
}

console.log('=== Kernos Baseline Benchmark ===\n');

const r1 = bench(
  '1. 84-hole region + extrude(10)',
  () => {
    const region = make84HoleRegion();
    return extrude(region, 10);
  },
  3,
);
const plate = r1.result;
console.log(
  `${r1.name.padEnd(40)} ${r1.median.toFixed(1).padStart(8)} ms  (faces=${plate.faces().length}, edges=${plate.edges().length})`,
);

const r2 = bench(
  '2. 84-hole plate faceMeshes(0.12, 12)',
  () => faceMeshes(plate, 0.12, 12),
  3,
);
const plateTris = r2.result.reduce((sum, m) => sum + m.triangles.length / 3, 0);
console.log(
  `${r2.name.padEnd(40)} ${r2.median.toFixed(1).padStart(8)} ms  (tris=${plateTris})`,
);

const box = Box(40, 30, 20);
const r3 = bench('3. Box 12-edge fillet(R=3)', () => box.fillet(box.edges(), 3), 5);
const filleted = r3.result;
console.log(
  `${r3.name.padEnd(40)} ${r3.median.toFixed(1).padStart(8)} ms  (faces=${filleted.faces().length})`,
);

const r4 = bench('4. Filleted box faceMeshes(null, 6)', () => faceMeshes(filleted, null, 6), 5);
const filletTris = r4.result.reduce((sum, m) => sum + m.triangles.length / 3, 0);
console.log(
  `${r4.name.padEnd(40)} ${r4.median.toFixed(1).padStart(8)} ms  (tris=${filletTris})`,
);

const r5 = bench(
  '5. 20 sequential cylinder cuts',
  () => {
    let part = Box(100, 50, 15);
    for (let i = 0; i < 20; i++) {
      const x = -40 + (i % 10) * 9;
      const y = i < 10 ? -10 : 10;
      part = part.cut(Cylinder(2.5, 30).translate([x, y, 0]));
    }
    return part;
  },
  3,
);
console.log(
  `${r5.name.padEnd(40)} ${r5.median.toFixed(1).padStart(8)} ms  (faces=${r5.result.faces().length})`,
);

// Twisted loft that triggers 'halving' vs 'grid'
const s1 = Rectangle(40, 20);
const s2 = Rectangle(30, 30).rotate(Axis.Z, 45).translate([0, 0, 40]);
const twisted = loft([s1, s2]);
const r6 = bench('6. Twisted loft faceMeshes(0.05, 12)', () => faceMeshes(twisted, 0.05, 12), 3);
const loftTris = r6.result.reduce((sum, m) => sum + m.triangles.length / 3, 0);
const loftFaceTris = r6.result.map((m) => m.triangles.length / 3);
console.log(
  `${r6.name.padEnd(40)} ${r6.median.toFixed(1).padStart(8)} ms  (totalTris=${loftTris}, perFace=[${loftFaceTris.join(',')}])`,
);
