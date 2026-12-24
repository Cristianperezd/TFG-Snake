import { colOf, type Direction, DIRECTIONS, move, OPPOSITE, rowOf } from "../board";
import type { Agent, GameState, Random } from "../game";
import layers from "./policy.json";

/** What the PPO agent sees: 9 values, as `SnakeEnv.get_observation` in Python. */
export function observe({ body, food }: GameState, lastAction: number): number[] {
  const head = body[0];
  const safe = DIRECTIONS.map((direction) => {
    const cell = move(head, direction);
    return Number(cell !== -1 && body.indexOf(cell, 1) === -1);
  });
  return [
    Number(colOf(food) < colOf(head)),
    Number(colOf(food) > colOf(head)),
    Number(rowOf(food) < rowOf(head)),
    Number(rowOf(food) > rowOf(head)),
    lastAction,
    ...safe,
  ];
}

/** The policy network: two layers of 64 neurons. Returns the probability of each action. */
export function policy(observation: number[]): number[] {
  let values = observation;
  layers.forEach(({ weights, bias }, index) => {
    const sums = weights.map((row, i) => row.reduce((sum, w, j) => sum + w * values[j], bias[i]));
    values = index < layers.length - 1 ? sums.map(Math.tanh) : sums;
  });
  const highest = Math.max(...values);
  const exponentials = values.map((value) => Math.exp(value - highest));
  const total = exponentials.reduce((sum, value) => sum + value, 0);
  return exponentials.map((value) => value / total);
}

/** The pretrained PPO agent of the Python package. It decides one move at a time. */
export class PPO implements Agent {
  readonly plan: number[] = [];
  readonly explored: number[] = [];
  private lastAction = 0;

  constructor(private readonly random: Random = Math.random) {}

  next(state: GameState): Direction {
    const probabilities = policy(observe(state, this.lastAction));
    let rest = this.random();
    let action = probabilities.findIndex((p) => (rest -= p) < 0);
    if (action === -1) action = probabilities.length - 1;
    this.lastAction = action;
    // Turning back on itself is not possible: the snake goes on as it was
    const direction = DIRECTIONS[action];
    return direction === OPPOSITE[state.direction] ? state.direction : direction;
  }
}
