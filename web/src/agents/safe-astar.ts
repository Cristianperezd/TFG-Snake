import { CELLS, colOf, type Direction, DIRECTIONS, directionTo, move, rowOf } from "../board";
import type { Agent, GameState } from "../game";
import { Heap } from "./heap";

/*
 * Port of snake_ai/search/safe_astar.py, which explains the agent. In short: A*
 * that knows when the body will have left each cell, and that only eats if there
 * is still a way to the tail afterwards. Until there is, it follows its tail.
 */

/** Laps (moves / length) without eating before it stops being careful. */
export const PATIENCE = 3;

/** While it waits, it looks for a path to the food once every this many moves. */
export const SEARCH_EVERY = 4;

const NEIGHBOURS = Array.from({ length: CELLS }, (_, cell) =>
  DIRECTIONS.map((direction) => move(cell, direction)).filter((next) => next !== -1),
);

/** Moves from `start` to every cell through free cells; -1 if there is no way. */
function distances(start: number, taken: Uint8Array): Int16Array {
  const result = new Int16Array(CELLS).fill(-1);
  result[start] = 0;
  const queue = [start];
  for (const cell of queue) {
    for (const next of NEIGHBOURS[cell]) {
      if (result[next] !== -1 || taken[next]) continue;
      result[next] = result[cell] + 1;
      queue.push(next);
    }
  }
  return result;
}

function mark(body: readonly number[]): Uint8Array {
  const taken = new Uint8Array(CELLS);
  for (const cell of body) taken[cell] = 1;
  return taken;
}

/** True if there is a way from the head to the tail through free cells. */
function hasWayOut(body: readonly number[]): boolean {
  const taken = mark(body);
  taken[body[0]] = 0;
  return distances(body[body.length - 1], taken)[body[0]] !== -1;
}

export class SafeAStar implements Agent {
  plan: number[] = [];
  explored: number[] = [];
  private waited = 0;

  next(state: GameState): Direction | null {
    if (this.plan.length === 0) {
      const path = this.search(state);
      if (!path) return null;
      this.plan = path;
    }
    return directionTo(state.body[0], this.plan.shift()!);
  }

  /** The path to the food if it is safe, or one move to wait. */
  search({ body, food }: GameState): number[] | null {
    const patient = this.waited <= PATIENCE * body.length;
    if (this.waited % SEARCH_EVERY === 0 || !patient) {
      const path = this.findPath(body, food);
      if (path) {
        const after = [...[...path].reverse(), ...body].slice(0, body.length + 1);
        if (!patient || after.length === CELLS || hasWayOut(after)) {
          this.waited = 0;
          return path;
        }
      }
    }
    this.waited++;
    const cell = this.wait(body, food);
    if (cell === food) this.waited = 0;
    return cell === null ? null : [cell];
  }

  /**
   * A* over cells. A step costs 1, plus 1 for each free cell around the new one.
   * It keeps only the cheapest way to each cell, so the path may not be the best.
   */
  private findPath(body: readonly number[], food: number): number[] | null {
    this.explored = [];
    // Moves until the snake has left each cell
    const freeAt = new Int16Array(CELLS);
    body.forEach((cell, i) => (freeAt[cell] = body.length - i));
    const h = (cell: number) =>
      Math.abs(rowOf(cell) - rowOf(food)) + Math.abs(colOf(cell) - colOf(food));

    const cost = new Int32Array(CELLS).fill(2 ** 30);
    const moves = new Int16Array(CELLS);
    const parent = new Int16Array(CELLS);
    const done = new Uint8Array(CELLS);
    const queue = new Heap<[number, number, number]>((a, b) => a[0] < b[0] || (a[0] === b[0] && a[1] < b[1]));
    let order = 0;
    cost[body[0]] = 0;
    queue.push([h(body[0]), order, body[0]]);
    while (queue.size > 0) {
      const cell = queue.pop()[2];
      if (done[cell]) continue;
      done[cell] = 1;
      this.explored.push(cell);
      if (cell === food) {
        const path = [];
        for (let c = cell; c !== body[0]; c = parent[c]) path.push(c);
        return path.reverse();
      }
      const time = moves[cell] + 1;
      for (const next of NEIGHBOURS[cell]) {
        if (done[next] || freeAt[next] > time) continue;
        let total = cost[cell] + 1;
        for (const around of NEIGHBOURS[next]) if (freeAt[around] <= time) total++;
        if (total >= cost[next]) continue;
        cost[next] = total;
        moves[next] = time;
        parent[next] = cell;
        queue.push([total + h(next), ++order, next]);
      }
    }
    return null;
  }

  /** The move that leaves the longest way to the tail, or null if none leaves one. */
  private wait(body: readonly number[], food: number): number | null {
    const taken = mark(body);
    taken[body[body.length - 1]] = 0; // The tail moves away
    const toTail = distances(body[body.length - 2], taken);
    let best: number | null = null;
    for (const cell of NEIGHBOURS[body[0]]) {
      if (cell === food || toTail[cell] < 1) continue;
      if (best === null || toTail[cell] > toTail[best]) best = cell;
    }
    if (best !== null) return best;
    // Eating may be the only move left
    return NEIGHBOURS[body[0]].includes(food) && hasWayOut([food, ...body]) ? food : null;
  }
}
