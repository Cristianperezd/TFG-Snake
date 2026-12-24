import { COLS, type Direction, directionTo, ROWS, rowOf } from "../board";
import type { Agent, GameState } from "../game";

/*
 * Port of snake_ai/search/cycle.py, which explains the algorithm. In short: the
 * snake's body is always a stretch of a cycle through the board, so it can never
 * get trapped, and before each apple the free part of the cycle is rearranged to
 * reach the apple sooner. The board has an odd number of cells, so the corner and
 * its diagonal neighbour take turns in the cycle.
 */

const CORNER = 0;
const DIAGONAL = COLS + 1;

/** A cycle through every cell but the corner. */
export function firstCycle(): number[] {
  const cells: number[] = [];
  const add = (row: number, col: number) => cells.push(row * COLS + col);
  for (let row = 1; row < ROWS; row++) add(row, 0);
  for (let row = ROWS - 1; row > 2; row--) {
    if (row % 2 === 0) for (let col = 1; col < COLS; col++) add(row, col);
    else for (let col = COLS - 1; col > 0; col--) add(row, col);
  }
  for (let col = 1; col < COLS; col++) add(2, col);
  for (let col = COLS - 1; col > 1; col--) {
    for (const row of col % 2 === 0 ? [1, 0] : [0, 1]) add(row, col);
  }
  add(0, 1);
  add(1, 1);
  return cells;
}

const rotate = (cycle: number[], start: number) => [...cycle.slice(start), ...cycle.slice(0, start)];

/** True if the cycle starts at the head and the body is right behind it. */
function follows(cycle: readonly number[], body: readonly number[]) {
  return body.every((cell, i) => cycle[(cycle.length - i) % cycle.length] === cell);
}

function startCycle(body: readonly number[]): number[] | null {
  const cycle = firstCycle();
  const reflected = cycle.map((cell) => (cell % COLS) * COLS + rowOf(cell));
  for (const option of [cycle, [...cycle].reverse(), reflected, [...reflected].reverse()]) {
    const start = option.indexOf(body[0]);
    if (start === -1) continue;
    const rotated = rotate(option, start);
    if (follows(rotated, body)) return rotated;
  }
  return null;
}

/** For each free edge (i to i + 1), the free edges beside it in the opposite direction. */
function parallelEdges(cycle: number[], length: number): number[][] {
  const size = cycle.length;
  const free = size - length + 1;
  const index = new Int16Array(COLS * ROWS).fill(-1);
  cycle.forEach((cell, i) => (index[cell] = i));
  const turn = index[DIAGONAL] !== -1 ? index[DIAGONAL] : index[CORNER];
  const fixed = (i: number) => i === turn || i === (turn - 1 + size) % size;

  const parallel: number[][] = [];
  for (let i = 0; i < free; i++) {
    const beside: number[] = [];
    if (!fixed(i)) {
      const start = cycle[i];
      const end = cycle[(i + 1) % size];
      const horizontal = Math.abs(start - end) === 1;
      for (const offset of horizontal ? [-COLS, COLS] : [-1, 1]) {
        if (!horizontal && rowOf(start + offset) !== rowOf(start)) continue;
        const j = index[end + offset] ?? -1;
        if (j === -1 || j >= free || fixed(j)) continue;
        if (cycle[(j + 1) % size] === start + offset) beside.push(j);
      }
    }
    parallel.push(beside);
  }
  return parallel;
}

type Change = { distance: number; i: number; j: number; k: number; a: number };

function bestChange(cycle: number[], length: number, distance: number): Change | null {
  const parallel = parallelEdges(cycle, length);
  let best: Change | null = null;
  let bestDistance = distance;
  for (let i = 0; i < parallel.length; i++) {
    for (const j of parallel[i]) {
      if (j <= i) continue;
      const loop = j - i;
      const foodInLoop = i < distance && distance <= j;
      if (!foodInLoop && i >= distance) continue;
      for (let a = i + 1; a < j; a++) {
        for (const k of parallel[a]) {
          if (i <= k && k <= j) continue;
          let after: number;
          if (foodInLoop) {
            const before = k < i ? k : k - loop;
            after = before + 1 + ((distance - a - 1 + loop) % loop);
          } else {
            after = distance - (k >= distance ? loop : 0);
          }
          if (after < bestDistance) {
            bestDistance = after;
            best = { distance: after, i, j, k, a };
          }
        }
      }
    }
  }
  return best;
}

function applyChange(cycle: number[], { i, j, k, a }: Change): number[] {
  const loop = [...cycle.slice(a + 1, j + 1), ...cycle.slice(i + 1, a + 1)];
  if (k < i) {
    return [...cycle.slice(0, k + 1), ...loop, ...cycle.slice(k + 1, i + 1), ...cycle.slice(j + 1)];
  }
  return [...cycle.slice(0, i + 1), ...cycle.slice(j + 1, k + 1), ...loop, ...cycle.slice(k + 1)];
}

/** Rearrange the free part of the cycle to reach the food in fewer moves. */
function shorten(cycle: number[], length: number, food: number): number[] {
  let distance = cycle.indexOf(food);
  for (;;) {
    const change = bestChange(cycle, length, distance);
    if (!change) return cycle;
    distance = change.distance;
    cycle = applyChange(cycle, change);
  }
}

/** Follows a cycle, shortened before each apple. It always fills the board. */
export class Cycle implements Agent {
  plan: number[] = [];
  readonly explored: number[] = [];
  /** The cycle as of the last search; only its order matters for drawing. */
  cycle: number[] | null = null;

  next(state: GameState): Direction | null {
    if (this.plan.length === 0) {
      const path = this.search(state);
      if (!path) return null;
      this.plan = path;
    }
    return directionTo(state.body[0], this.plan.shift()!);
  }

  search({ body, food }: GameState): number[] | null {
    let cycle = this.cycle && follows(this.cycle, body) ? this.cycle : startCycle(body);
    if (!cycle) return null;
    const size = cycle.length;
    const length = body.length;

    let path: number[] = [];
    if (!cycle.includes(food)) {
      // Go round until the snake has left the cell that takes turns with the food
      const turn = cycle.indexOf(food === CORNER ? DIAGONAL : CORNER) || size;
      const wait = length === size ? turn - 1 : Math.max(0, turn - (size - length));
      path = cycle.slice(1, wait + 1);
      cycle = rotate(cycle, wait);
      cycle[(turn - wait) % size] = food;
    }

    cycle = shorten(cycle, length, food);
    const distance = cycle.indexOf(food);
    path.push(...cycle.slice(1, distance + 1));
    this.cycle = rotate(cycle, distance);
    return path;
  }
}
