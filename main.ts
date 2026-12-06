// Rubik's Cube solver for make.fun program/v1.
//
// Approach: a Kociemba two-phase solver built from first principles.
// The cubie model (corner/edge permutation + orientation) and every move
// table are derived geometrically from 3D coordinates at startup, so no
// memorised permutation tables are needed. Phase 1 reduces the cube to
// the subgroup G1 = <U, D, R2, L2, F2, B2> using twist / flip / slice
// coordinates with BFS pruning tables; phase 2 solves inside G1 using
// corner-permutation / UD-edge-permutation / slice-permutation
// coordinates, also with BFS pruning tables.
//
// To beat a plain first-solution two-phase search, the solver enumerates
// many phase-1 reductions (of a few lengths around the minimum) and
// solves phase 2 optimally (IDA*) for each promising endpoint, keeping
// the shortest total. It repeats this under several whole-cube
// orientations, which changes which axis phase 1 reduces around.
// All search effort is bounded by fixed node budgets (never wall time),
// so two executions write identical bytes.

import { readdirSync, readFileSync, mkdirSync, writeFileSync, existsSync } from "node:fs";
import { join } from "node:path";

// ---------------------------------------------------------------- geometry
// Faces in Kociemba order: U R F D L B. Axes: R = +x, U = +y, F = +z.
const FACE_DIR = [
  [0, 1, 0], [1, 0, 0], [0, 0, 1], [0, -1, 0], [-1, 0, 0], [0, 0, -1],
];
const FACE_NAME = ["U", "R", "F", "D", "L", "B"];
const FACE_AXIS = [0, 1, 2, 0, 1, 2]; // U/D, R/L, F/B

type Vec = number[];

function rotVec(v: Vec, face: number): Vec {
  const [x, y, z] = v;
  switch (face) {
    case 0: return [-z, y, x]; // U, clockwise seen from +y
    case 3: return [z, y, -x]; // D
    case 1: return [x, z, -y]; // R, clockwise seen from +x
    case 4: return [x, -z, y]; // L
    case 2: return [y, -x, z]; // F, clockwise seen from +z
    default: return [-y, x, z]; // B
  }
}
function rotVecPow(v: Vec, face: number, power: number): Vec {
  let r = v;
  for (let i = 0; i < power; i++) r = rotVec(r, face);
  return r;
}
const key3 = (v: Vec) => `${v[0]},${v[1]},${v[2]}`;
function axisOf(v: Vec): number {
  return v[0] !== 0 ? 0 : v[1] !== 0 ? 1 : 2;
}
function faceOfDir(v: Vec): number {
  for (let f = 0; f < 6; f++) if (key3(FACE_DIR[f]) === key3(v)) return f;
  throw new Error("bad direction");
}

// Corner positions: URF UFL ULB UBR DFR DLF DBL DRB
const CORNER_POS: Vec[] = [
  [1, 1, 1], [-1, 1, 1], [-1, 1, -1], [1, 1, -1],
  [1, -1, 1], [-1, -1, 1], [-1, -1, -1], [1, -1, -1],
];
// Edge positions: UR UF UL UB DR DF DL DB FR FL BL BR
const EDGE_POS: Vec[] = [
  [1, 1, 0], [0, 1, 1], [-1, 1, 0], [0, 1, -1],
  [1, -1, 0], [0, -1, 1], [-1, -1, 0], [0, -1, -1],
  [1, 0, 1], [-1, 0, 1], [-1, 0, -1], [1, 0, -1],
];
const cornerIndex = new Map(CORNER_POS.map((p, i) => [key3(p), i]));
const edgeIndex = new Map(EDGE_POS.map((p, i) => [key3(p), i]));

// Facelet layout: sticker index -> (cubie position, outward normal).
// Rows/cols as seen looking at each face from outside, in the usual net.
const stickerPos: Vec[] = [];
const stickerNormal: Vec[] = [];
const stickerIndex = new Map<string, number>();
for (let face = 0; face < 6; face++) {
  for (let row = 0; row < 3; row++) {
    for (let col = 0; col < 3; col++) {
      let p: Vec;
      switch (face) {
        case 0: p = [col - 1, 1, row - 1]; break; // U: B at top
        case 1: p = [1, 1 - row, 1 - col]; break; // R: F at left
        case 2: p = [col - 1, 1 - row, 1]; break; // F
        case 3: p = [col - 1, -1, 1 - row]; break; // D: F at top
        case 4: p = [-1, 1 - row, col - 1]; break; // L: B at left
        default: p = [1 - col, 1 - row, -1]; break; // B: R at left
      }
      const idx = face * 9 + row * 3 + col;
      stickerPos[idx] = p;
      stickerNormal[idx] = FACE_DIR[face];
      stickerIndex.set(`${key3(p)}|${key3(FACE_DIR[face])}`, idx);
    }
  }
}
const faceletAt = (pos: Vec, normal: Vec) =>
  stickerIndex.get(`${key3(pos)}|${key3(normal)}`)!;

// Corner orientation frame per position: [U/D direction, then the x/z
// directions in the order that makes the triple right-handed]. The
// orientation of a corner is the index in this frame of the direction
// its U/D-coloured sticker faces (0 = on the U/D face). With the
// right-handed convention the orientations sum to 0 mod 3.
function det3(a: Vec, b: Vec, c: Vec): number {
  return (
    a[0] * (b[1] * c[2] - b[2] * c[1]) -
    a[1] * (b[0] * c[2] - b[2] * c[0]) +
    a[2] * (b[0] * c[1] - b[1] * c[0])
  );
}
const cornerFrame: Vec[][] = CORNER_POS.map((p) => {
  const dy = [0, p[1], 0], dx = [p[0], 0, 0], dz = [0, 0, p[2]];
  return det3(dy, dx, dz) > 0 ? [dy, dx, dz] : [dy, dz, dx];
});

// Outward directions of an edge position, and its reference direction
// (U/D for UD-layer edges, F/B for slice edges).
function edgeDirs(p: Vec): Vec[] {
  const dirs: Vec[] = [];
  if (p[0] !== 0) dirs.push([p[0], 0, 0]);
  if (p[1] !== 0) dirs.push([0, p[1], 0]);
  if (p[2] !== 0) dirs.push([0, 0, p[2]]);
  return dirs;
}
function edgeRefDir(p: Vec): Vec {
  return p[1] !== 0 ? [0, p[1], 0] : [0, 0, p[2]];
}

// ------------------------------------------------------------- cubie state
interface Cubie {
  cp: number[]; co: number[]; ep: number[]; eo: number[];
}
const solvedCubie = (): Cubie => ({
  cp: [0, 1, 2, 3, 4, 5, 6, 7],
  co: [0, 0, 0, 0, 0, 0, 0, 0],
  ep: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
  eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
});

// Home colours of each cubie (face indices), and its primary colour:
// U/D colour for corners and UD edges, F/B colour for slice edges.
function homeColours(pos: Vec): number[] {
  const cols: number[] = [];
  if (pos[0] !== 0) cols.push(faceOfDir([pos[0], 0, 0]));
  if (pos[1] !== 0) cols.push(faceOfDir([0, pos[1], 0]));
  if (pos[2] !== 0) cols.push(faceOfDir([0, 0, pos[2]]));
  return cols;
}
const cornerColours = CORNER_POS.map(homeColours);
const edgeColours = EDGE_POS.map(homeColours);
const cornerPrimary = cornerColours.map((c) => c.find((f) => f === 0 || f === 3)!);
const edgePrimary = EDGE_POS.map((p, i) =>
  p[1] !== 0
    ? edgeColours[i].find((f) => f === 0 || f === 3)!
    : edgeColours[i].find((f) => f === 2 || f === 5)!,
);
const colourKey = (cols: number[]) => [...cols].sort((a, b) => a - b).join(",");
const cornerByColours = new Map(cornerColours.map((c, i) => [colourKey(c), i]));
const edgeByColours = new Map(edgeColours.map((c, i) => [colourKey(c), i]));

function parseFacelets(s: string): Cubie {
  const st = solvedCubie();
  const colourAt = (pos: Vec, normal: Vec) =>
    FACE_NAME.indexOf(s[faceletAt(pos, normal)]);
  for (let i = 0; i < 8; i++) {
    const p = CORNER_POS[i];
    const dirs = [[p[0], 0, 0], [0, p[1], 0], [0, 0, p[2]]];
    const cols = dirs.map((d) => colourAt(p, d));
    const cubie = cornerByColours.get(colourKey(cols))!;
    st.cp[i] = cubie;
    const primaryDir = dirs[cols.indexOf(cornerPrimary[cubie])];
    st.co[i] = cornerFrame[i].findIndex((d) => key3(d) === key3(primaryDir));
  }
  for (let i = 0; i < 12; i++) {
    const p = EDGE_POS[i];
    const dirs = edgeDirs(p);
    const cols = dirs.map((d) => colourAt(p, d));
    const cubie = edgeByColours.get(colourKey(cols))!;
    st.ep[i] = cubie;
    const primaryDir = dirs[cols.indexOf(edgePrimary[cubie])];
    st.eo[i] = axisOf(primaryDir) === axisOf(edgeRefDir(p)) ? 0 : 1;
  }
  return st;
}

// ------------------------------------------------------------ move effects
// Move encoding: move = face * 3 + (power - 1), power 1/2/3 = cw/half/ccw.
const moveFace = (m: number) => (m / 3) | 0;
const movePower = (m: number) => (m % 3) + 1;

// For each move: where each corner/edge position goes, and how the
// orientation value transforms. Derived purely from the geometry.
const cornerDest: number[][] = [];
const cornerCoTrans: number[][][] = [];
const edgeDest: number[][] = [];
const edgeEoTrans: number[][][] = [];
for (let m = 0; m < 18; m++) {
  const face = moveFace(m), power = movePower(m);
  const inLayer = (p: Vec) =>
    p[0] * FACE_DIR[face][0] + p[1] * FACE_DIR[face][1] + p[2] * FACE_DIR[face][2] === 1;
  cornerDest.push(CORNER_POS.map((p) =>
    inLayer(p) ? cornerIndex.get(key3(rotVecPow(p, face, power)))! : CORNER_POS.indexOf(p),
  ));
  cornerCoTrans.push(CORNER_POS.map((p, i) => {
    if (!inLayer(p)) return [0, 1, 2];
    const j = cornerDest[m][i];
    return [0, 1, 2].map((co) => {
      const v = rotVecPow(cornerFrame[i][co], face, power);
      return cornerFrame[j].findIndex((d) => key3(d) === key3(v));
    });
  }));
  edgeDest.push(EDGE_POS.map((p) =>
    inLayer(p) ? edgeIndex.get(key3(rotVecPow(p, face, power)))! : EDGE_POS.indexOf(p),
  ));
  edgeEoTrans.push(EDGE_POS.map((p, i) => {
    if (!inLayer(p)) return [0, 1];
    const j = edgeDest[m][i];
    const ref = edgeRefDir(p);
    const other = edgeDirs(p).find((d) => key3(d) !== key3(ref))!;
    return [ref, other].map((d) => {
      const v = rotVecPow(d, face, power);
      return axisOf(v) === axisOf(edgeRefDir(EDGE_POS[j])) ? 0 : 1;
    });
  }));
}

function applyMove(st: Cubie, m: number): Cubie {
  const out = solvedCubie();
  for (let i = 0; i < 8; i++) {
    const j = cornerDest[m][i];
    out.cp[j] = st.cp[i];
    out.co[j] = cornerCoTrans[m][i][st.co[i]];
  }
  for (let i = 0; i < 12; i++) {
    const j = edgeDest[m][i];
    out.ep[j] = st.ep[i];
    out.eo[j] = edgeEoTrans[m][i][st.eo[i]];
  }
  return out;
}

// -------------------------------------------------------------- coordinates
const POW3 = [1, 3, 9, 27, 81, 243, 729];
const FACT = [1, 1, 2, 6, 24, 120, 720, 5040, 40320];
function binom(n: number, k: number): number {
  if (k < 0 || k > n) return 0;
  let r = 1;
  for (let i = 0; i < k; i++) r = (r * (n - i)) / (i + 1);
  return r;
}

const twistOf = (co: number[]) => co.slice(0, 7).reduce((a, c, i) => a + c * POW3[i], 0);
function twistDecode(t: number): number[] {
  const co = new Array(8).fill(0);
  let sum = 0;
  for (let i = 0; i < 7; i++) { co[i] = t % 3; sum += co[i]; t = (t / 3) | 0; }
  co[7] = (3 - (sum % 3)) % 3;
  return co;
}
const flipOf = (eo: number[]) => eo.slice(0, 11).reduce((a, c, i) => a + (c << i), 0);
function flipDecode(f: number): number[] {
  const eo = new Array(12).fill(0);
  let sum = 0;
  for (let i = 0; i < 11; i++) { eo[i] = (f >> i) & 1; sum += eo[i]; }
  eo[11] = sum & 1;
  return eo;
}
// Slice coordinate: which 4 of the 12 edge positions hold slice edges,
// ranked in colex order. Goal (positions 8,9,10,11) ranks to 494.
function sliceOf(ep: number[]): number {
  const pos: number[] = [];
  for (let i = 0; i < 12; i++) if (ep[i] >= 8) pos.push(i);
  return binom(pos[0], 1) + binom(pos[1], 2) + binom(pos[2], 3) + binom(pos[3], 4);
}
function sliceDecode(s: number): number[] {
  const pos = [0, 0, 0, 0];
  for (let k = 4; k >= 1; k--) {
    let n = k - 1;
    while (binom(n + 1, k) <= s) n++;
    pos[k - 1] = n;
    s -= binom(n, k);
  }
  const ep = new Array(12).fill(-1);
  pos.forEach((p, i) => (ep[p] = 8 + i));
  let next = 0;
  for (let i = 0; i < 12; i++) if (ep[i] < 0) ep[i] = next++;
  return ep;
}
const SLICE_GOAL = 494;

function permEncode(p: number[]): number {
  let rank = 0;
  for (let i = 0; i < p.length; i++) {
    let smaller = 0;
    for (let j = i + 1; j < p.length; j++) if (p[j] < p[i]) smaller++;
    rank += smaller * FACT[p.length - 1 - i];
  }
  return rank;
}
function permEncodeRange(p: number[], start: number, len: number): number {
  let rank = 0;
  for (let i = 0; i < len; i++) {
    let smaller = 0;
    for (let j = i + 1; j < len; j++) if (p[start + j] < p[start + i]) smaller++;
    rank += smaller * FACT[len - 1 - i];
  }
  return rank;
}
function permDecode(rank: number, n: number): number[] {
  const avail = Array.from({ length: n }, (_, i) => i);
  const p: number[] = [];
  for (let i = n - 1; i >= 0; i--) {
    const idx = (rank / FACT[i]) | 0;
    rank %= FACT[i];
    p.push(avail.splice(idx, 1)[0]);
  }
  return p;
}

// Phase-2 moves: U, U2, U', D, D2, D', R2, L2, F2, B2.
const P2_MOVES = [0, 1, 2, 9, 10, 11, 4, 13, 7, 16];

// --------------------------------------------------------------- move tables
function buildMoveTables() {
  const twistMove = new Uint16Array(2187 * 18);
  for (let t = 0; t < 2187; t++) {
    const st = solvedCubie();
    st.co = twistDecode(t);
    for (let m = 0; m < 18; m++) twistMove[t * 18 + m] = twistOf(applyMove(st, m).co);
  }
  const flipMove = new Uint16Array(2048 * 18);
  for (let f = 0; f < 2048; f++) {
    const st = solvedCubie();
    st.eo = flipDecode(f);
    for (let m = 0; m < 18; m++) flipMove[f * 18 + m] = flipOf(applyMove(st, m).eo);
  }
  const sliceMove = new Uint16Array(495 * 18);
  for (let s = 0; s < 495; s++) {
    const st = solvedCubie();
    st.ep = sliceDecode(s);
    for (let m = 0; m < 18; m++) sliceMove[s * 18 + m] = sliceOf(applyMove(st, m).ep);
  }
  const cornerMove = new Uint16Array(40320 * 18);
  const tmpPerm = new Array(12).fill(0);
  for (let c = 0; c < 40320; c++) {
    const cp = permDecode(c, 8);
    for (let m = 0; m < 18; m++) {
      for (let i = 0; i < 8; i++) tmpPerm[cornerDest[m][i]] = cp[i];
      cornerMove[c * 18 + m] = permEncodeRange(tmpPerm, 0, 8);
    }
  }
  const udEdgeMove = new Uint16Array(40320 * 10);
  for (let e = 0; e < 40320; e++) {
    const ep = [...permDecode(e, 8), 8, 9, 10, 11];
    for (let i = 0; i < 10; i++) {
      const m = P2_MOVES[i];
      for (let j = 0; j < 12; j++) tmpPerm[edgeDest[m][j]] = ep[j];
      udEdgeMove[e * 10 + i] = permEncodeRange(tmpPerm, 0, 8);
    }
  }
  const slicePermMove = new Uint8Array(24 * 10);
  for (let s = 0; s < 24; s++) {
    const st = solvedCubie();
    st.ep = [0, 1, 2, 3, 4, 5, 6, 7, ...permDecode(s, 4).map((x) => x + 8)];
    P2_MOVES.forEach((m, i) => {
      slicePermMove[s * 10 + i] = permEncode(applyMove(st, m).ep.slice(8).map((x) => x - 8));
    });
  }
  return { twistMove, flipMove, sliceMove, cornerMove, udEdgeMove, slicePermMove };
}
const MT = buildMoveTables();

// ------------------------------------------------------------ pruning tables
// BFS distances in paired-coordinate spaces; admissible heuristics.
function bfsPair(
  sizeA: number, sizeB: number, goalA: number, goalB: number,
  moveA: Uint16Array, strideA: number,
  moveB: Uint16Array | Uint8Array, strideB: number,
  moves: number,
): Uint8Array {
  const dist = new Uint8Array(sizeA * sizeB).fill(255);
  const queueA = new Int32Array(sizeA * sizeB);
  const queueB = new Int32Array(sizeA * sizeB);
  // Pre-scale A transitions so the inner loop is two lookups and an add.
  const moveAScaled = new Int32Array(sizeA * strideA);
  for (let a = 0; a < sizeA; a++) {
    for (let m = 0; m < strideA; m++) {
      moveAScaled[a * strideA + m] = moveA[a * strideA + m] * sizeB;
    }
  }
  let head = 0, tail = 0;
  dist[goalA * sizeB + goalB] = 0;
  queueA[tail] = goalA;
  queueB[tail] = goalB;
  tail++;
  while (head < tail) {
    const a = queueA[head];
    const b = queueB[head];
    head++;
    const d = dist[a * sizeB + b] + 1;
    const aBase = a * strideA;
    const bBase = b * strideB;
    for (let m = 0; m < moves; m++) {
      const idx = moveAScaled[aBase + m] + moveB[bBase + m];
      if (dist[idx] === 255) {
        dist[idx] = d;
        queueA[tail] = (idx / sizeB) | 0;
        queueB[tail] = idx % sizeB;
        tail++;
      }
    }
  }
  return dist;
}
const twistSlicePrune = bfsPair(2187, 495, 0, SLICE_GOAL, MT.twistMove, 18, MT.sliceMove, 18, 18);
const flipSlicePrune = bfsPair(2048, 495, 0, SLICE_GOAL, MT.flipMove, 18, MT.sliceMove, 18, 18);
const twistFlipPrune = bfsPair(2187, 2048, 0, 0, MT.twistMove, 18, MT.flipMove, 18, 18);
// Corner-permutation pruning needs phase-2 moves only (cornerMove is
// indexed by all 18 moves), so it gets its own BFS.
function bfsCornerSlice(): Uint8Array {
  const dist = new Uint8Array(40320 * 24).fill(255);
  const queue = new Int32Array(40320 * 24);
  let head = 0, tail = 0;
  dist[0] = 0;
  queue[tail++] = 0;
  while (head < tail) {
    const cur = queue[head++];
    const cp = (cur / 24) | 0, sp = cur % 24;
    const d = dist[cur] + 1;
    for (let i = 0; i < 10; i++) {
      const idx = MT.cornerMove[cp * 18 + P2_MOVES[i]] * 24 + MT.slicePermMove[sp * 10 + i];
      if (dist[idx] === 255) { dist[idx] = d; queue[tail++] = idx; }
    }
  }
  return dist;
}
const cornerSlicePrune = bfsCornerSlice();
const udEdgeSlicePrune = bfsPair(40320, 24, 0, 0, MT.udEdgeMove, 10, MT.slicePermMove, 10, 10);
// Distance to solved corner permutation under all 18 moves: an
// admissible lower bound on the total remaining moves from any state,
// used to prune and order phase-1 search.
const cornerPermDist = (() => {
  const dist = new Uint8Array(40320).fill(255);
  const queue = new Int32Array(40320);
  let head = 0, tail = 0;
  dist[0] = 0;
  queue[tail++] = 0;
  while (head < tail) {
    const cur = queue[head++];
    const d = dist[cur] + 1;
    for (let m = 0; m < 18; m++) {
      const idx = MT.cornerMove[cur * 18 + m];
      if (dist[idx] === 255) { dist[idx] = d; queue[tail++] = idx; }
    }
  }
  return dist;
})();

if (process.env.CUBE_DEBUG) {
  console.error(`tables ready at ${process.uptime().toFixed(2)}s`);
}
const phase1Heuristic = (twist: number, flip: number, slice: number) =>
  Math.max(
    twistSlicePrune[twist * 495 + slice],
    flipSlicePrune[flip * 495 + slice],
    twistFlipPrune[twist * 2048 + flip],
  );
const phase2Heuristic = (cp: number, ep: number, sp: number) =>
  Math.max(cornerSlicePrune[cp * 24 + sp], udEdgeSlicePrune[ep * 24 + sp]);

// ------------------------------------------------------------------- search
interface Budget { phase1Nodes: number; phase2Nodes: number; endpoints: number }

const MOVE_FACE = Array.from({ length: 18 }, (_, m) => (m / 3) | 0);
const MOVE_AXIS = MOVE_FACE.map((f) => FACE_AXIS[f]);

// Canonical move-sequence pruning: never turn the same face twice in a
// row, and for opposite faces (which commute) keep a fixed order.
function moveAllowed(face: number, lastFace: number): boolean {
  if (lastFace < 0) return true;
  if (face === lastFace) return false;
  if (FACE_AXIS[face] === FACE_AXIS[lastFace] && face < lastFace) return false;
  return true;
}

// Phase 2 IDA*: optimal solution within maxDepth, or null. Node budget
// is decremented in `budget`; exhausting it aborts the search.
function solvePhase2(
  cp: number, ep: number, sp: number, maxDepth: number, budget: Budget,
): number[] | null {
  const path: number[] = [];
  const childKey = new Float64Array(32 * 10);
  const dfs = (cp: number, ep: number, sp: number, rem: number, lastFace: number): boolean => {
    if (budget.phase2Nodes-- <= 0) return false;
    if (rem === 0) return cp === 0 && ep === 0 && sp === 0;
    if (phase2Heuristic(cp, ep, sp) > rem) return false;
    // Children packed into per-depth slots, insertion-sorted by
    // resulting heuristic (best first).
    const base = path.length * 10;
    const lastAxis = lastFace >= 0 ? FACE_AXIS[lastFace] : -1;
    let count = 0;
    for (let i = 0; i < 10; i++) {
      const m = P2_MOVES[i];
      const face = MOVE_FACE[m];
      if (face === lastFace) continue;
      if (MOVE_AXIS[m] === lastAxis && face < lastFace) continue;
      const ncp = MT.cornerMove[cp * 18 + m];
      const nep = MT.udEdgeMove[ep * 10 + i];
      const nsp = MT.slicePermMove[sp * 10 + i];
      const h = Math.max(cornerSlicePrune[ncp * 24 + nsp], udEdgeSlicePrune[nep * 24 + nsp]);
      if (h > rem - 1) continue;
      const key = h * 2199023255552 + ((i * 65536 + ncp) * 65536 + nep) * 32 + nsp;
      let j = count++;
      while (j > 0 && childKey[base + j - 1] > key) {
        childKey[base + j] = childKey[base + j - 1];
        j--;
      }
      childKey[base + j] = key;
    }
    for (let j = 0; j < count; j++) {
      let packed = childKey[base + j] % 2199023255552;
      const nsp = packed % 32;
      packed = (packed - nsp) / 32;
      const nep = packed % 65536;
      packed = (packed - nep) / 65536;
      const ncp = packed % 65536;
      const i = (packed - ncp) / 65536;
      path.push(P2_MOVES[i]);
      if (dfs(ncp, nep, nsp, rem - 1, MOVE_FACE[P2_MOVES[i]])) return true;
      path.pop();
      if (budget.phase2Nodes <= 0) return false;
    }
    return false;
  };
  for (let depth = phase2Heuristic(cp, ep, sp); depth <= maxDepth; depth++) {
    path.length = 0;
    if (dfs(cp, ep, sp, depth, -1)) return [...path];
    if (budget.phase2Nodes <= 0) return null;
  }
  return null;
}

// Merge adjacent same-face moves (e.g. at the phase junction).
function simplify(moves: number[]): number[] {
  const out: number[] = [];
  for (const m of moves) {
    if (out.length && moveFace(out[out.length - 1]) === moveFace(m)) {
      const power = (movePower(out[out.length - 1]) + movePower(m)) % 4;
      out.pop();
      if (power !== 0) out.push(moveFace(m) * 3 + power - 1);
    } else {
      out.push(m);
    }
  }
  return out;
}

// Solve one cubie state under one orientation, improving on `best`.
function solveOriented(st: Cubie, best: number[], budget: Budget): number[] {
  const twist0 = twistOf(st.co);
  const flip0 = flipOf(st.eo);
  const slice0 = sliceOf(st.ep);
  const cp0 = permEncode(st.cp);
  const minPhase1 = phase1Heuristic(twist0, flip0, slice0);
  const path: number[] = [];
  // Phase-2 endpoint states already evaluated at a given phase-1 depth;
  // reaching the same endpoint no shallower cannot improve the total.
  const seenEndpoints = new Map<number, number>();

  // Deterministic RNG (mulberry32) seeded from the cubie state, used
  // to diversify search order and sampling. Fixed seed => fixed output.
  let rngState = (twist0 * 2654435761 + flip0 * 40503 + slice0 * 97 + cp0) >>> 0;
  const rng = () => {
    rngState = (rngState + 0x6d2b79f5) >>> 0;
    let t = rngState;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };

  // Promising G1 endpoints are collected first and solved in order of
  // increasing depth + phase-2 lower bound, so the phase-2 budget is
  // spent on the endpoints most likely to beat the current best.
  interface Candidate {
    depth: number; lb: number; cp: number; ep: number; sp: number; moves: number[];
  }
  const candidates: Candidate[] = [];
  const epBufA = new Array(12).fill(0);
  const epBufB = new Array(12).fill(0);
  const collectEndpoint = (cpCoord: number, moves: number[]) => {
    budget.endpoints++;
    // Replay phase-1 moves on the edge permutation to get phase-2 coords.
    let epArr = epBufA;
    let epNext = epBufB;
    for (let i = 0; i < 12; i++) epArr[i] = st.ep[i];
    for (const m of moves) {
      for (let i = 0; i < 12; i++) epNext[edgeDest[m][i]] = epArr[i];
      const tmp = epArr; epArr = epNext; epNext = tmp;
    }
    const epCoord = permEncodeRange(epArr, 0, 8);
    const spCoord = permEncodeRange(epArr, 8, 4);
    const endpointKey = (cpCoord * 40320 + epCoord) * 24 + spCoord;
    const seenAt = seenEndpoints.get(endpointKey);
    if (seenAt !== undefined && seenAt <= moves.length) return;
    seenEndpoints.set(endpointKey, moves.length);
    const lb = phase2Heuristic(cpCoord, epCoord, spCoord);
    if (moves.length + lb >= best.length) return;
    candidates.push({
      depth: moves.length, lb, cp: cpCoord, ep: epCoord, sp: spCoord,
      moves: [...moves],
    });
  };
  const processCandidates = () => {
    candidates.sort((a, b) => a.depth + a.lb - (b.depth + b.lb) || a.depth - b.depth);
    for (const cand of candidates) {
      if (budget.phase2Nodes <= 0) break;
      if (cand.depth + cand.lb >= best.length) continue;
      const phase2 = solvePhase2(
        cand.cp, cand.ep, cand.sp, best.length - 1 - cand.depth, budget,
      );
      if (phase2) {
        const total = simplify([...cand.moves, ...phase2]);
        if (total.length < best.length) best = total;
      }
    }
    candidates.length = 0;
  };

  // Packed child keys: score in the high bits, then move/twist/flip/
  // slice fields, so sorting children is a single-array insertion sort.
  const childKey = new Float64Array(32 * 18);
  const noiseTable = new Float64Array(4096);
  for (let i = 0; i < 4096; i++) noiseTable[i] = rng();
  let noiseIdx = 0;

  // Depth-first search over phase-1 move sequences with a depth cap.
  // Reaching G1 evaluates the endpoint, but the search continues past
  // it (up to the cap): a longer phase 1 that lands on a much easier
  // phase 2 often wins overall, which is exactly how plain two-phase
  // solutions get shortened. The cap rises round by round so shallow
  // endpoints are found before the search spends its budget deep.
  const dfs1 = (
    twist: number, flip: number, slice: number, cpCoord: number,
    lastFace: number, cap: number,
  ) => {
    if (budget.phase1Nodes-- <= 0) return;
    const depth = path.length;
    const h = phase1Heuristic(twist, flip, slice);
    if (depth + h > cap || depth + h >= best.length) return;
    if (depth + cornerPermDist[cpCoord] >= best.length) return;
    if (h === 0 && depth > 0) collectEndpoint(cpCoord, path);
    if (depth >= cap) return;
    // Children in preallocated per-depth slots, insertion-sorted by
    // heuristic plus small deterministic noise (which diversifies
    // which subtree a budget-limited deep round explores first).
    const base = depth * 18;
    const lastAxis = lastFace >= 0 ? FACE_AXIS[lastFace] : -1;
    let count = 0;
    for (let m = 0; m < 18; m++) {
      const face = MOVE_FACE[m];
      if (face === lastFace) continue;
      if (MOVE_AXIS[m] === lastAxis && face < lastFace) continue;
      const nt = MT.twistMove[twist * 18 + m];
      const nf = MT.flipMove[flip * 18 + m];
      const ns = MT.sliceMove[slice * 18 + m];
      const nh = Math.max(
        twistSlicePrune[nt * 495 + ns], flipSlicePrune[nf * 495 + ns],
        twistFlipPrune[nt * 2048 + nf],
      );
      if (depth + 1 + nh > cap || depth + 1 + nh >= best.length) continue;
      const ncp = MT.cornerMove[cpCoord * 18 + m];
      if (depth + 1 + cornerPermDist[ncp] >= best.length) continue;
      const scoreQ = nh * 4 + ((noiseTable[noiseIdx++ & 4095] * 3) | 0);
      const key = scoreQ * 137438953472 +
        ((m * 4096 + nt) * 2048 + nf) * 512 + ns;
      let i = count++;
      while (i > 0 && childKey[base + i - 1] > key) {
        childKey[base + i] = childKey[base + i - 1];
        i--;
      }
      childKey[base + i] = key;
    }
    for (let i = 0; i < count; i++) {
      let packed = childKey[base + i] % 137438953472;
      const ns = packed % 512;
      packed = (packed - ns) / 512;
      const nf = packed % 2048;
      packed = (packed - nf) / 2048;
      const nt = packed % 4096;
      const m = (packed - nt) / 4096;
      path.push(m);
      dfs1(nt, nf, ns, MT.cornerMove[cpCoord * 18 + m], MOVE_FACE[m], cap);
      path.pop();
      if (budget.phase1Nodes <= 0 || budget.phase2Nodes <= 0) return;
    }
  };

  // The placeholder upper bound (40) would make the first search
  // wander, so cap it at 24; the first rounds tighten it to a real
  // solution's length automatically.
  const savedBest = best;
  if (best.length > 24) best = new Array(24).fill(0);
  for (let cap = minPhase1; cap <= minPhase1 + 3; cap++) {
    if (cap >= best.length) break;
    dfs1(twist0, flip0, slice0, cp0, -1, cap);
    processCandidates();
    if (budget.phase1Nodes <= 0 || budget.phase2Nodes <= 0) break;
    if (best.length <= 16) break;
  }
  for (let cap = minPhase1 + 4; cap <= minPhase1 + 8; cap++) {
    if (cap >= best.length) break;
    dfs1(twist0, flip0, slice0, cp0, -1, cap);
    processCandidates();
    if (budget.phase1Nodes <= 0 || budget.phase2Nodes <= 0) break;
    if (best.length <= 16) break;
  }
  if (best.length === 24 && savedBest.length > 24) best = savedBest;
  return best;
}

// ------------------------------------------------------- whole-cube rotation
// Rotations as signed permutation matrices (rows = images of x, y, z axes
// are handled by mapping direction vectors). We use the six orientations
// that send the U/D axis to each of the six face directions.
type Mat = number[][];
const ROTATIONS: Mat[] = (() => {
  const rots: Mat[] = [];
  const axes = [0, 1, 2];
  for (const perm of [[0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]]) {
    for (const s0 of [1, -1]) for (const s1 of [1, -1]) for (const s2 of [1, -1]) {
      const signs = [s0, s1, s2];
      // Matrix columns are images of basis vectors; determinant must be +1.
      const col = axes.map((a) => {
        const v = [0, 0, 0];
        v[perm[a]] = signs[a];
        return v;
      });
      if (det3(col[0], col[1], col[2]) !== 1) continue;
      rots.push(col);
    }
  }
  return rots;
})();
function applyMat(mat: Mat, v: Vec): Vec {
  return [
    mat[0][0] * v[0] + mat[1][0] * v[1] + mat[2][0] * v[2],
    mat[0][1] * v[0] + mat[1][1] * v[1] + mat[2][1] * v[2],
    mat[0][2] * v[0] + mat[1][2] * v[1] + mat[2][2] * v[2],
  ];
}
function invertMat(mat: Mat): Mat {
  // Signed permutation matrix: transpose is the inverse; re-express in
  // the same column convention.
  const inv: Mat = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
  for (let a = 0; a < 3; a++)
    for (let b = 0; b < 3; b++) inv[a][b] = mat[b][a];
  // inv[a] must be the image of basis a: that is row a of the original
  // column matrix read as a vector, which the transpose above gives
  // only if we then treat rows as columns consistently. Build directly:
  const cols: Mat = [0, 1, 2].map((a) => {
    const e = [0, 0, 0];
    e[a] = 1;
    // Find v with applyMat(mat, v) = e by trying signed basis vectors.
    for (let b = 0; b < 3; b++) for (const s of [1, -1]) {
      const v = [0, 0, 0];
      v[b] = s;
      if (key3(applyMat(mat, v)) === key3(e)) return v;
    }
    return e;
  });
  return cols;
}

// Rotate a facelet string by `mat`, relabelling colours so centres match
// their new faces. Returns the rotated string.
function rotateFacelets(s: string, mat: Mat): string {
  const out = new Array(54).fill("?");
  for (let i = 0; i < 54; i++) {
    const pos = applyMat(mat, stickerPos[i]);
    const normal = applyMat(mat, stickerNormal[i]);
    const colourDir = FACE_DIR[FACE_NAME.indexOf(s[i])];
    const newColour = FACE_NAME[faceOfDir(applyMat(mat, colourDir))];
    out[faceletAt(pos, normal)] = newColour;
  }
  return out.join("");
}

// Pick orientations: what changes the phase-1 subgroup is which cube
// axis becomes U/D, and what changes the flip coordinate is which axis
// becomes F/B. That gives 3 x 2 = 6 genuinely different searches
// (sign flips of an axis leave both coordinates unchanged). Identity
// first.
const ORIENTATIONS: Mat[] = (() => {
  const chosen: Mat[] = [];
  const seen = new Set<string>();
  const lineKey = (v: Vec) => key3(v.map((x) => Math.abs(x)));
  const sorted = [...ROTATIONS].sort((a, b) => {
    const score = (m: Mat) => {
      const imgY = applyMat(m, [0, 1, 0]);
      const imgZ = applyMat(m, [0, 0, 1]);
      if (imgY[1] === 1 && imgZ[2] === 1) return 0; // identity
      return imgY[1] !== 0 ? 1 : imgY[2] !== 0 ? 2 : 3;
    };
    return score(a) - score(b);
  });
  for (const mat of sorted) {
    const k = `${lineKey(applyMat(mat, [0, 1, 0]))}|${lineKey(applyMat(mat, [0, 0, 1]))}`;
    if (seen.has(k)) continue;
    seen.add(k);
    chosen.push(mat);
    if (chosen.length >= 6) break;
  }
  return chosen;
})();

function solveCube(facelets: string): number[] {
  // Already solved: the empty move string is optimal.
  if (FACE_NAME.every((f, i) => facelets.slice(i * 9, i * 9 + 9) === f.repeat(9))) {
    return [];
  }
  let best: number[] = new Array(40).fill(0); // placeholder upper bound
  let haveBest = false;
  for (const mat of ORIENTATIONS) {
    const rotated = rotateFacelets(facelets, mat);
    const st = parseFacelets(rotated);
    const budget: Budget = {
      phase1Nodes: haveBest ? 390_000 : 550_000,
      phase2Nodes: 900_000,
      endpoints: 0,
    };
    const before = haveBest ? best.length : 40;
    const candidate = solveOriented(st, haveBest ? best : new Array(40).fill(0), budget);
    if (process.env.CUBE_DEBUG) {
      console.error(
        `orient axis=${key3(applyMat(mat, [0, 1, 0]))} best=${candidate.length} ` +
        `p1left=${budget.phase1Nodes} p2left=${budget.phase2Nodes} endpoints=${budget.endpoints}`,
      );
    }
    if (candidate.length < before) {
      // Map moves back: a move on face f in the rotated frame is a move
      // on the face whose direction the inverse rotation sends f to.
      const inv = invertMat(mat);
      best = candidate.map((m) => {
        const dir = applyMat(inv, FACE_DIR[moveFace(m)]);
        return faceOfDir(dir) * 3 + movePower(m) - 1;
      });
      haveBest = true;
    }
    if (best.length <= 16) break;
  }
  return simplify(best);
}

const moveToString = (m: number) =>
  FACE_NAME[moveFace(m)] + (movePower(m) === 2 ? "2" : movePower(m) === 3 ? "'" : "");

// ---------------------------------------------------------------------- main
function main() {
  const inputDir = process.env.INPUT_DIR || "/input";
  const outputDir = process.env.OUTPUT_DIR || "/output";
  let ids: string[] = [];
  if (existsSync(inputDir)) {
    ids = readdirSync(inputDir, { withFileTypes: true })
      .filter((e) => e.isDirectory())
      .map((e) => e.name)
      .sort();
  }
  if (ids.length === 0) {
    ids = Array.from({ length: 10 }, (_, i) => `i${String(i + 1).padStart(3, "0")}`);
  }
  for (const id of ids) {
    const raw = readFileSync(join(inputDir, id, "cube.txt"), "utf8");
    const facelets = raw.replace(/[^URFDLB]/g, "");
    const moves = solveCube(facelets);
    if (process.env.CUBE_DEBUG) {
      console.error(`${id}: ${moves.length} moves`);
    }
    mkdirSync(join(outputDir, id), { recursive: true });
    writeFileSync(join(outputDir, id, "solution.txt"), moves.map(moveToString).join(" ") + "\n");
  }
}

main();
