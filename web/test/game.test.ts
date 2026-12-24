import { expect, it } from "vitest";
import { PPO } from "../src/agents/ppo";
import { SafeAStar } from "../src/agents/safe-astar";
import { CELLS, COLS } from "../src/board";
import { Game, seededRandom } from "../src/game";

it("ends when the snake leaves the board, keeping it whole", () => {
  const game = new Game(seededRandom(1));
  game.food = CELLS - 1;
  while (game.advance());
  expect(game.end).toBe("collision");
  expect(game.body).toEqual([12, 12 + COLS, 12 + 2 * COLS]);
});

it("the snake can move to the cell its tail is leaving, but not bite itself", () => {
  const game = new Game(seededRandom(1));
  game.food = 0;
  game.body = [300, 301, 326, 325];
  game.direction = "DOWN";
  expect(game.advance()).toBe(true);
  game.body = [300, 301, 326, 325, 324];
  expect(game.advance()).toBe(false);
  expect(game.end).toBe("collision");
});

it.each([1, 2, 3, 4, 5, 6, 7, 8])("Safe A* almost fills the board (seed %i)", (seed) => {
  const game = new Game(seededRandom(seed));
  const agent = new SafeAStar();
  while (game.advance(agent));
  expect(game.score).toBeGreaterThan(580);
  expect(game.end).not.toBe("collision");
});

it("games with the same seed are the same", () => {
  const play = () => {
    const game = new Game(seededRandom(5));
    const agent = new PPO(seededRandom(6));
    while (game.advance(agent));
    return [game.score, game.moves];
  };
  expect(play()).toEqual(play());
});

it("PPO plays as well as in Python (34 apples on average)", () => {
  let total = 0;
  for (let seed = 0; seed < 100; seed++) {
    const game = new Game(seededRandom(seed));
    const agent = new PPO(seededRandom(1000 + seed));
    while (game.advance(agent));
    total += game.score;
  }
  expect(total / 100).toBeGreaterThan(29);
  expect(total / 100).toBeLessThan(39);
});
