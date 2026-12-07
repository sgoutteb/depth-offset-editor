// Runs the real resizeGrid() of the editor page and checks it with non-zero offsets.
// Usage: node tests/test_grid_resize.js interface/template.html
const fs = require('fs');
const html = fs.readFileSync(process.argv[2], 'utf8');
const src = html.match(/function resizeGrid\(n\) \{[\s\S]*?\n\}/)[0];
let N, k; const $ = () => ({ textContent: '' }); const save = () => {}; const draw = () => {};
eval(src.replace('function resizeGrid', 'globalThis.resizeGrid = function'));
// 10x10 grid with all-different offsets: k = 10*row + col - 50 (-50..+49)
function fresh(n) { N = n; k = Array.from({length: n}, (_, r) => Array.from({length: n}, (_, q) => 10 * r + q - 50)); }
// physical position (0..1) of a cell centre
const centre = (i, n) => (i + 0.5) / n;
let fails = 0;
function check(label, ref, refN) {
  // every new cell must take the offset of the old cell containing its centre
  for (let r = 0; r < N; r++) for (let q = 0; q < N; q++) {
    const orr = Math.floor(centre(r, N) * refN), oq = Math.floor(centre(q, N) * refN);
    if (k[r][q] !== ref[orr][oq]) { fails++; if (fails < 5) console.log('FAIL', label, r, q, k[r][q], ref[orr][oq]); }
  }
  console.log(label.padEnd(28), 'grid', N + 'x' + N, 'ok');
}
for (const n of [5, 7, 13, 15, 20, 26]) {
  fresh(10); const ref = k.map(l => l.slice()); resizeGrid(n); check(`10 -> ${n}`, ref, 10);
}
// round trip: enlarge then go back must give the original grid exactly
for (const n of [13, 15, 20, 26]) {
  fresh(10); const ref = k.map(l => l.slice()); resizeGrid(n); resizeGrid(10);
  const same = JSON.stringify(k) === JSON.stringify(ref); if (!same) fails++;
  console.log(`round trip 10 -> ${n} -> 10`.padEnd(28), same ? 'identical' : 'DIFFERENT');
}
// shrink then enlarge: one value per large cell is expected; geometry must stay consistent
fresh(10); resizeGrid(5); const k5 = k.map(l => l.slice()); resizeGrid(10); check('10 -> 5 -> 10 (vs 5x5 grid)', k5, 5);
console.log(fails ? `FAILURES: ${fails}` : 'ALL TESTS PASSED');
