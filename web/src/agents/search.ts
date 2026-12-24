import { CELLS, colOf, type Direction, DIRECTIONS, directionTo, move, rowOf } from "../board";
import type { Agent, GameState } from "../game";
import { Heap } from "./heap";

/** GBFS gives up a search after expanding this many nodes, as in the thesis. */
const MAX_EXPANDED_NODES = 2000;

/** The thesis measures h in pixels (20 per cell) and g in moves. */
const BLOCK = 20;

interface Node {
  body: number[];
  /** The cells of the body as the bits of an integer: which cells are taken. */
  occupied: bigint;
  parent: Node | null;
  h: number;
  g: number;
  /** Order in which the node entered the queue. */
  order: number;
}

const BIT = Array.from({ length: CELLS }, (_, cell) => 1n << BigInt(cell));

function distance(from: number, to: number) {
  return (Math.abs(rowOf(from) - rowOf(to)) + Math.abs(colOf(from) - colOf(to))) * BLOCK;
}

function root(state: GameState): Node {
  return {
    body: [...state.body],
    occupied: state.body.reduce((bits, cell) => bits | BIT[cell], 0n),
    parent: null,
    h: distance(state.body[0], state.food),
    g: 1,
    order: 0,
  };
}

function children(node: Node, food: number): Node[] {
  const result: Node[] = [];
  const rest = node.body.slice(0, -1);
  const withoutTail = node.occupied ^ BIT[node.body[node.body.length - 1]];
  for (const direction of DIRECTIONS) {
    const cell = move(node.body[0], direction);
    if (cell === -1 || node.occupied & BIT[cell]) continue;
    result.push({
      body: [cell, ...rest],
      occupied: withoutTail | BIT[cell],
      parent: node,
      h: distance(cell, food),
      g: node.g + 1,
      order: 0,
    });
  }
  return result;
}

// A Set of bigints is slow: V8 only hashes their lowest 64 bits
const key = (node: Node) => node.occupied.toString(36);

/** Plans a path to each apple, then follows it. */
abstract class PathAgent implements Agent {
  plan: number[] = [];
  explored: number[] = [];

  next(state: GameState): Direction | null {
    if (this.plan.length === 0) {
      const path = this.search(state);
      if (!path) return null;
      this.plan = path;
    }
    return directionTo(state.body[0], this.plan.shift()!);
  }

  /** The cells from the snake's head to the food, or null if there is no path. */
  abstract search(state: GameState): number[] | null;

  protected path(node: Node): number[] {
    const cells: number[] = [];
    for (let n = node; n.parent; n = n.parent) cells.push(n.body[0]);
    return cells.reverse();
  }
}

/** Greedy Best-First Search: always expands the node closest to the food. */
export class GBFS extends PathAgent {
  search(state: GameState) {
    this.explored = [];
    const queue = new Heap<Node>((a, b) => a.h < b.h);
    const visited = new Set<string>();
    queue.push(root(state));
    while (queue.size > 0) {
      const node = queue.pop();
      this.explored.push(node.body[0]);
      visited.add(key(node));
      if (this.explored.length > MAX_EXPANDED_NODES) return null;
      if (node.body[0] === state.food) return this.path(node);
      for (const child of children(node, state.food)) {
        if (!visited.has(key(child))) queue.push(child);
      }
    }
    return null;
  }
}

/** A* with the pruning of the thesis: a cell is only reached again at a lower cost. */
export class AStar extends PathAgent {
  search(state: GameState) {
    this.explored = [];
    const cost = (node: Node) => node.h + node.g;
    const queue = new Heap<Node>((a, b) => cost(a) < cost(b) || (cost(a) === cost(b) && a.order < b.order));
    const visited = new Set<string>();
    const best = new Map<number, number>();
    let order = 0;
    queue.push(root(state));
    while (queue.size > 0) {
      const node = queue.pop();
      this.explored.push(node.body[0]);
      visited.add(key(node));
      if (node.body[0] === state.food) return this.path(node);
      for (const child of children(node, state.food)) {
        const cell = child.body[0];
        if (cost(child) >= (best.get(cell) ?? Infinity)) continue;
        best.set(cell, cost(child));
        if (visited.has(key(child))) continue;
        child.order = ++order;
        queue.push(child);
      }
    }
    return null;
  }
}
