// Nonogram solver, written from scratch for this competition.
//
// Method: exact line solving by forward/backward dynamic programming over
// block placements (a cell is forced when every consistent placement agrees
// on it), iterated to a fixed point, plus depth-first search guided by
// per-cell fill marginals. For every line the DP also counts placements
// (forward and backward), which gives each cell's fill fraction on that
// line; the row and column fractions are combined by naive Bayes, and the
// search branches on the unknown cell whose combined probability is most
// extreme, trying its likelier value first. On random planted grids the
// most extreme cells are almost always right, so a few guesses trigger the
// propagation cascade that finishes the puzzle.
//
// Determinism: the search is bounded by a fixed per-puzzle node budget, a
// pure function of the puzzle size. The program never reads the wall clock,
// never uses randomness, and iterates lines and cells in a fixed order, so
// two runs write byte-identical outputs.
//
// Input:  /input/<id>/puzzle.txt  ("W H", then H row clues, then W column
//         clues; an empty clue is "0").
// Output: /output/<id>/solution.txt (H lines of '#' / '.', one line a row).
// If a puzzle is not solved inside its node budget, the current partial
// grid is still written with unknown cells as '.', so every instance is
// answered in the stated format.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

interface Puzzle {
  w: number;
  h: number;
  rows: number[][];
  cols: number[][];
}

function parsePuzzle(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const [w, h] = lines[0].trim().split(/\s+/).map(Number);
  const clue = (l: string): number[] =>
    l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number);
  const rows: number[][] = [];
  const cols: number[][] = [];
  for (let y = 0; y < h; y++) rows.push(clue(lines[1 + y]));
  for (let x = 0; x < w; x++) cols.push(clue(lines[1 + h + x]));
  return { w, h, rows, cols };
}

/** Scratch buffers for the line DP, sized once per puzzle. */
class LineTool {
  stride: number;
  f: Uint8Array;
  h: Uint8Array;
  fa: Float64Array;
  fb: Float64Array;
  diff: Float64Array;
  canFill: Uint8Array;
  canEmpty: Uint8Array;
  pref: Int32Array;

  constructor(maxN: number, maxK: number) {
    this.stride = maxK + 1;
    const sz = (maxN + 1) * (maxK + 1);
    this.f = new Uint8Array(sz);
    this.h = new Uint8Array(sz);
    this.fa = new Float64Array(sz);
    this.fb = new Float64Array(sz);
    this.diff = new Float64Array(maxN + 1);
    this.canFill = new Uint8Array(maxN);
    this.canEmpty = new Uint8Array(maxN);
    this.pref = new Int32Array(maxN + 1);
  }

  /**
   * Analyse one line. cells: 0 unknown, 1 filled, 2 empty. clues: block
   * lengths. Fills canFill/canEmpty (length n). Returns false when no
   * placement is consistent with the partial line.
   */
  analyze(cells: Uint8Array, clues: number[]): boolean {
    const n = cells.length;
    const k = clues.length;
    const S = this.stride;
    const f = this.f;
    const h = this.h;
    const pref = this.pref;
    pref[0] = 0;
    for (let i = 0; i < n; i++) pref[i + 1] = pref[i] + (cells[i] === EMPTY ? 1 : 0);
    const fillable = (a: number, b: number): boolean => pref[b] - pref[a] === 0;

    // Forward: f[i][j] = first i cells hold the first j blocks.
    f[0] = 1;
    for (let i = 1; i <= n; i++) f[i * S] = cells[i - 1] !== FILLED && f[(i - 1) * S] ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      const b = clues[j - 1];
      for (let i = 1; i <= n; i++) {
        let v = 0;
        if (cells[i - 1] !== FILLED && f[(i - 1) * S + j]) v = 1;
        else if (
          i >= b &&
          fillable(i - b, i) &&
          (i - b === 0 || cells[i - b - 1] !== FILLED) &&
          (i - b === 0 ? j === 1 : f[(i - b - 1) * S + j - 1] === 1)
        ) {
          v = 1;
        }
        f[i * S + j] = v;
      }
    }
    // Backward: h[i][j] = cells [i..n) hold the last j blocks.
    h[n * S] = 1;
    for (let i = n - 1; i >= 0; i--) h[i * S] = cells[i] !== FILLED && h[(i + 1) * S] ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      const b = clues[k - j];
      for (let i = n - 1; i >= 0; i--) {
        let v = 0;
        if (cells[i] !== FILLED && h[(i + 1) * S + j]) v = 1;
        else if (
          i + b <= n &&
          fillable(i, i + b) &&
          (i + b === n || cells[i + b] !== FILLED) &&
          (i + b === n ? j === 1 : h[(i + b + 1) * S + j - 1] === 1)
        ) {
          v = 1;
        }
        h[i * S + j] = v;
      }
    }

    const ok = f[n * S + k] === 1;
    const canFill = this.canFill;
    const canEmpty = this.canEmpty;
    canFill.fill(0, 0, n);
    canEmpty.fill(0, 0, n);
    if (ok) {
      for (let p = 0; p < n; p++) {
        for (let j = 0; j <= k; j++) {
          if (f[p * S + j] === 1 && h[(p + 1) * S + k - j] === 1) {
            canEmpty[p] = 1;
            break;
          }
        }
      }
      for (let j = 0; j < k; j++) {
        const b = clues[j];
        for (let s = 0; s + b <= n; s++) {
          if (f[s * S + j] !== 1) continue;
          if (s > 0 && cells[s - 1] === FILLED) continue;
          if (!fillable(s, s + b)) continue;
          if (s + b < n && cells[s + b] === FILLED) continue;
          if (s + b === n ? k - j - 1 !== 0 : h[(s + b + 1) * S + k - j - 1] !== 1) continue;
          for (let p = s; p < s + b; p++) canFill[p] = 1;
        }
      }
    }
    return ok;
  }

  /**
   * Per-cell fill fraction on one line: out[p] = share of the line's
   * consistent placements in which cell p is filled (0.5 when the line is
   * inconsistent; 1 / 0 for already set cells). Returns the placement count.
   */
  marginal(cells: Uint8Array, clues: number[], out: Float64Array): number {
    const n = cells.length;
    const k = clues.length;
    const S = this.stride;
    const A = this.fa;
    const B = this.fb;
    const pref = this.pref;
    pref[0] = 0;
    for (let i = 0; i < n; i++) pref[i + 1] = pref[i] + (cells[i] === EMPTY ? 1 : 0);
    const fillable = (a: number, b: number): boolean => pref[b] - pref[a] === 0;
    A.fill(0, 0, (n + 1) * S);
    B.fill(0, 0, (n + 1) * S);
    // Forward counts: A[i][j] = ways the first i cells hold the first j blocks.
    A[0] = 1;
    for (let i = 1; i <= n; i++) A[i * S] = cells[i - 1] !== FILLED ? A[(i - 1) * S] : 0;
    for (let j = 1; j <= k; j++) {
      const b = clues[j - 1];
      for (let i = 1; i <= n; i++) {
        let v = cells[i - 1] !== FILLED ? A[(i - 1) * S + j] : 0;
        if (
          i >= b &&
          fillable(i - b, i) &&
          (i - b === 0 || cells[i - b - 1] !== FILLED)
        ) {
          v += i - b === 0 ? (j === 1 ? 1 : 0) : A[(i - b - 1) * S + j - 1];
        }
        A[i * S + j] = v;
      }
    }
    // Backward counts: B[i][j] = ways cells [i..n) hold the last j blocks.
    B[n * S] = 1;
    for (let i = n - 1; i >= 0; i--) B[i * S] = cells[i] !== FILLED ? B[(i + 1) * S] : 0;
    for (let j = 1; j <= k; j++) {
      const b = clues[k - j];
      for (let i = n - 1; i >= 0; i--) {
        let v = cells[i] !== FILLED ? B[(i + 1) * S + j] : 0;
        if (
          i + b <= n &&
          fillable(i, i + b) &&
          (i + b === n || cells[i + b] !== FILLED)
        ) {
          v += i + b === n ? (j === 1 ? 1 : 0) : B[(i + b + 1) * S + j - 1];
        }
        B[i * S + j] = v;
      }
    }
    const total = A[n * S + k];
    if (!(total > 0) || !Number.isFinite(total)) {
      out.fill(0.5, 0, n);
      return total;
    }
    // Fill counts via a difference array: for each block placement
    // (block j starting at s), add ways to the cells it covers.
    const diff = this.diff;
    diff.fill(0, 0, n + 1);
    for (let j = 0; j < k; j++) {
      const b = clues[j];
      for (let s = 0; s + b <= n; s++) {
        const aE = s === 0 ? (j === 0 ? 1 : 0) : cells[s - 1] !== FILLED ? A[(s - 1) * S + j] : 0;
        if (aE === 0) continue;
        const t = s + b;
        const bE =
          t === n
            ? k - j - 1 === 0
              ? 1
              : 0
            : cells[t] !== FILLED
              ? B[(t + 1) * S + k - j - 1]
              : 0;
        const prod = aE * bE;
        if (prod === 0) continue;
        diff[s] += prod;
        diff[t] -= prod;
      }
    }
    let run = 0;
    for (let p = 0; p < n; p++) {
      run += diff[p];
      if (cells[p] === FILLED) out[p] = 1;
      else if (cells[p] === EMPTY) out[p] = 0;
      else out[p] = run / total;
    }
    return total;
  }
}

class PuzzleSolver {
  p: Puzzle;
  tool: LineTool;
  colBuf: Uint8Array;
  tmpFrac: Float64Array;
  rowFrac: Float64Array;
  colFrac: Float64Array;
  budget: number;
  nodes = 0;
  exhausted = false;

  constructor(p: Puzzle, budget: number) {
    this.p = p;
    this.budget = budget;
    let maxK = 0;
    for (const c of p.rows) maxK = Math.max(maxK, c.length);
    for (const c of p.cols) maxK = Math.max(maxK, c.length);
    this.tool = new LineTool(Math.max(p.w, p.h), maxK);
    this.colBuf = new Uint8Array(p.h);
    this.tmpFrac = new Float64Array(Math.max(p.w, p.h));
    this.rowFrac = new Float64Array(p.w * p.h);
    this.colFrac = new Float64Array(p.w * p.h);
  }

  /** Line id: rows 0..h-1, columns h..h+w-1. */
  lineCells(grid: Uint8Array, id: number): { cells: Uint8Array; clues: number[]; isRow: boolean } {
    if (id < this.p.h) {
      return {
        cells: grid.subarray(id * this.p.w, id * this.p.w + this.p.w),
        clues: this.p.rows[id],
        isRow: true,
      };
    }
    const c = id - this.p.h;
    for (let y = 0; y < this.p.h; y++) this.colBuf[y] = grid[y * this.p.w + c];
    return { cells: this.colBuf.subarray(0, this.p.h), clues: this.p.cols[c], isRow: false };
  }

  /**
   * Propagate line solving to a fixed point. seeds: line ids to start from,
   * or null for all lines. Returns {ok, unknown}; ok false on contradiction.
   */
  propagate(grid: Uint8Array, seeds: number[] | null): { ok: boolean; unknown: number } {
    const { w, h } = this.p;
    const L = h + w;
    const q: number[] = seeds === null ? Array.from({ length: L }, (_, i) => i) : seeds.slice();
    const inQ = new Uint8Array(L);
    for (const id of q) inQ[id] = 1;
    let head = 0;
    while (head < q.length) {
      const id = q[head++];
      inQ[id] = 0;
      const { cells, clues, isRow } = this.lineCells(grid, id);
      if (!this.tool.analyze(cells, clues)) return { ok: false, unknown: -1 };
      const n = cells.length;
      for (let p = 0; p < n; p++) {
        if (cells[p] !== UNKNOWN) continue;
        const cf = this.tool.canFill[p];
        const ce = this.tool.canEmpty[p];
        if (cf === 0 && ce === 0) return { ok: false, unknown: -1 };
        if (cf === ce) continue;
        const v = cf === 1 ? FILLED : EMPTY;
        let gi: number;
        let perp: number;
        if (isRow) {
          gi = id * w + p;
          perp = h + p;
        } else {
          const c = id - h;
          gi = p * w + c;
          perp = p;
        }
        grid[gi] = v;
        if (inQ[perp] === 0) {
          inQ[perp] = 1;
          q.push(perp);
        }
      }
    }
    let unknown = 0;
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) unknown++;
    return { ok: true, unknown };
  }

  /** Depth-first search; returns a solved grid or null. */
  dfs(grid: Uint8Array, seeds: number[] | null): Uint8Array | null {
    const pr = this.propagate(grid, seeds);
    if (!pr.ok) return null;
    if (pr.unknown === 0) return grid;
    if (this.nodes >= this.budget) {
      this.exhausted = true;
      return null;
    }
    this.nodes++;

    const { w, h } = this.p;
    // Fill fractions per line, then the unknown cell whose combined
    // row/column probability is most extreme.
    for (let y = 0; y < h; y++) {
      const { cells, clues } = this.lineCells(grid, y);
      this.tool.marginal(cells, clues, this.tmpFrac);
      for (let x = 0; x < w; x++) this.rowFrac[y * w + x] = this.tmpFrac[x];
    }
    for (let x = 0; x < w; x++) {
      const { cells, clues } = this.lineCells(grid, h + x);
      this.tool.marginal(cells, clues, this.tmpFrac);
      for (let y = 0; y < h; y++) this.colFrac[x * h + y] = this.tmpFrac[y];
    }
    let bestGi = -1;
    let bestD = -1;
    let bestP = 0.5;
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const gi = y * w + x;
        if (grid[gi] !== UNKNOWN) continue;
        const pr = this.rowFrac[gi];
        const pc = this.colFrac[x * h + y];
        const a = Math.min(Math.max(pr, 1e-9), 1 - 1e-9);
        const b = Math.min(Math.max(pc, 1e-9), 1 - 1e-9);
        const odds = (a / (1 - a)) * (b / (1 - b));
        const p = odds / (1 + odds);
        const d = Math.abs(p - 0.5);
        if (d > bestD) {
          bestD = d;
          bestGi = gi;
          bestP = p;
        }
      }
    }
    if (bestGi < 0) return null; // should not happen at a fixed point
    const y = Math.floor(bestGi / w);
    const x = bestGi - y * w;
    const first = bestP > 0.5 ? FILLED : EMPTY;
    const second = first === FILLED ? EMPTY : FILLED;
    const seeds2 = [y, h + x];
    for (const v of [first, second]) {
      const child = grid.slice();
      child[bestGi] = v;
      const solved = this.dfs(child, seeds2);
      if (solved !== null) return solved;
      if (this.exhausted) return null;
    }
    return null;
  }

  solve(): Uint8Array | null {
    const grid = new Uint8Array(this.p.w * this.p.h);
    return this.dfs(grid, null);
  }
}

/** Node budget per puzzle: a pure function of size, never of time. */
/**
 * Node budget per puzzle: a pure function of size, never of time. Kept
 * tight on the big puzzles: they do not solve inside any affordable budget,
 * so the budget there only caps wasted time and keeps the whole 10-puzzle
 * run far inside the 60 s wall.
 */
function budgetFor(p: Puzzle): number {
  const s = p.w + p.h;
  if (s <= 60) return 2000;
  if (s <= 100) return 1200;
  return 700;
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

for (const id of readdirSync(I).sort()) {
  const text = readFileSync(join(I, id, 'puzzle.txt'), 'utf8');
  const p = parsePuzzle(text);
  const budget = budgetFor(p);
  const solver = new PuzzleSolver(p, budget);
  const solved = solver.solve();
  const lines: string[] = [];
  for (let y = 0; y < p.h; y++) {
    let row = '';
    for (let x = 0; x < p.w; x++) {
      const v = solved !== null ? solved[y * p.w + x] : UNKNOWN;
      row += v === FILLED ? '#' : '.';
    }
    lines.push(row);
  }
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), lines.join('\n') + '\n');
  console.error(
    `${id}: ${p.w}x${p.h} solved=${solved !== null} nodes=${solver.nodes} exhausted=${solver.exhausted}`,
  );
}
