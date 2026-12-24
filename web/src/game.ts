import { CELLS, COLS, type Direction, move, ROWS } from "./board";

export type EndReason = "collision" | "no path" | "board full";

/** Returns numbers in [0, 1), like Math.random. */
export type Random = () => number;

/** A small seeded generator (mulberry32), so several games can share their apples. */
export function seededRandom(seed: number): Random {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = state;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** The part of a game that an agent sees. */
export interface GameState {
  /** Cells of the snake, head first. */
  readonly body: readonly number[];
  readonly direction: Direction;
  readonly food: number;
}

export interface Agent {
  /** The next move, or null when the agent gives up ("no path"). */
  next(state: GameState): Direction | null;
  /** Cells the agent plans to visit next, for drawing. */
  readonly plan: readonly number[];
  /** Cells its last search looked at, for drawing. */
  readonly explored: readonly number[];
  /** The whole cycle, for the agents that follow one. */
  readonly cycle?: readonly number[] | null;
}

/** The rules of the game, the same as `snake_ai.game` in Python. */
export class Game implements GameState {
  body: number[];
  direction: Direction = "UP";
  food: number;
  score = 0;
  moves = 0;
  end: EndReason | null = null;
  /** Where the tail was before the last move, for drawing. */
  lastTail: number;

  /** `nextFood` chooses the cell of each apple; by default, any free cell. */
  constructor(
    random: Random = Math.random,
    private readonly nextFood: (game: Game) => number = (game) => game.randomFreeCell(random),
  ) {
    const middle = Math.floor(ROWS / 2) * COLS + Math.floor(COLS / 2);
    this.body = [middle, middle + COLS, middle + 2 * COLS];
    this.lastTail = this.body[2];
    // The first apple always appears in the second column
    this.food = Math.floor(random() * ROWS) * COLS + 1;
  }

  /** Move the snake one cell. Return false when the game is over. */
  advance(agent: Agent | null = null): boolean {
    if (this.end) return false;
    if (agent) {
      const direction = agent.next(this);
      if (direction === null) return this.finish("no path");
      this.direction = direction;
    }
    this.moves++;
    const head = move(this.body[0], this.direction);
    const eats = head === this.food;
    this.lastTail = this.body[this.body.length - 1];
    if (!eats) this.body.pop();
    if (head === -1 || this.body.includes(head)) {
      if (!eats) this.body.push(this.lastTail); // Leave the snake as it was, for drawing
      return this.finish("collision");
    }
    this.body.unshift(head);
    if (eats) {
      this.score++;
      if (this.body.length === CELLS) return this.finish("board full");
      this.food = this.nextFood(this);
    }
    return true;
  }

  private finish(reason: EndReason): false {
    this.end = reason;
    return false;
  }

  private randomFreeCell(random: Random): number {
    const taken = new Set(this.body);
    let steps = Math.floor(random() * (CELLS - taken.size));
    for (let cell = 0; cell < CELLS; cell++) {
      if (!taken.has(cell) && steps-- === 0) return cell;
    }
    throw new Error("The board is full");
  }
}
