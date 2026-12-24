/** The web agents must play exactly as the Python ones, whose games are in tests/golden/. */

import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { Cycle } from "../src/agents/cycle";
import { observe, policy } from "../src/agents/ppo";
import { AStar, GBFS } from "../src/agents/search";
import { COLS, directionTo, MAX_SCORE } from "../src/board";
import { type Agent, Game } from "../src/game";

const golden = (name: string) =>
  readFileSync(new URL(`../../tests/golden/${name}`, import.meta.url), "utf8").trim();

/** Plays with the given apples, in order. */
function gameWith(foods: number[]) {
  const queue = [...foods];
  const game = new Game(undefined, () => queue.shift() ?? -2);
  game.food = queue.shift()!;
  return game;
}

/** A line of a trace: "score length x,y x,y" (head and food, in pixels). */
function parse(line: string) {
  const [score, length, head, food] = line.split(" ");
  const cell = (position: string) => {
    const [x, y] = position.split(",").map((value) => Number(value) / 20);
    return y * COLS + x;
  };
  return { score: Number(score), length: Number(length), head: cell(head), food: cell(food) };
}

describe("whole games are the same as in Python", () => {
  const games: [string, () => Agent][] = [
    ["astar_seed1.txt", () => new AStar()],
    ["astar_seed7.txt", () => new AStar()],
    ["astar_seed42.txt", () => new AStar()],
    ["gbfs_seed2.txt", () => new GBFS()],
    ["gbfs_seed5.txt", () => new GBFS()],
  ];
  it.each(games)("%s", (name, makeAgent) => {
    const trace = golden(name).split("\n").map(parse);
    const foods = trace.map((frame) => frame.food).filter((food, i, all) => food !== all[i - 1]);
    const game = gameWith(foods);
    const agent = makeAgent();
    trace.forEach(({ score, length, head }, frame) => {
      game.advance(agent);
      expect([game.score, game.body.length, game.body[0]], `frame ${frame}`).toEqual([score, length, head]);
    });
  });

  it("cycle_seed1.json", () => {
    const expected = JSON.parse(golden("cycle_seed1.json"));
    const game = gameWith(expected.foods);
    const agent = new Cycle();
    let moves = "";
    let playing = true;
    while (playing) {
      playing = game.advance(agent);
      moves += game.direction[0];
    }
    expect(game.end).toBe("board full");
    expect(game.score).toBe(MAX_SCORE);
    expect(moves === expected.moves).toBe(true);
  });
});

describe("single searches expand the same nodes as in Python", () => {
  const cases = golden("searches.jsonl").split("\n").map((line) => JSON.parse(line));
  it.each([
    ["astar", () => new AStar()],
    ["gbfs", () => new GBFS()],
  ] as const)("%s", (name, makeAgent) => {
    for (const { body, food, [name]: expected } of cases) {
      const cells = body.map(([x, y]: [number, number]) => y * COLS + x);
      const agent = makeAgent();
      const path = agent.search({ body: cells, food: food[1] * COLS + food[0], direction: "UP" });
      const pixels = agent.explored.map((c) => `${(c % COLS) * 20},${Math.floor(c / COLS) * 20}`);
      expect(agent.explored.length).toBe(expected.expanded);
      expect(createHash("sha256").update(pixels.join(" ")).digest("hex").slice(0, 16)).toBe(expected.sha256);
      const found = Array.isArray(expected.path);
      expect(path !== null).toBe(found);
      if (found) {
        const route = [cells[0], ...path!];
        // The first direction of a Python path is the one the snake already had
        expect(path!.map((cell, i) => directionTo(route[i], cell))).toEqual(expected.path.slice(1));
      }
    }
  });
});

it("the PPO network gives the same probabilities as Stable Baselines 3", () => {
  for (const sample of JSON.parse(golden("ppo_policy.json"))) {
    const seen = observe({ body: sample.body, food: sample.food, direction: "UP" }, sample.lastAction);
    expect(seen).toEqual(sample.observation);
    policy(seen).forEach((p, i) => expect(p).toBeCloseTo(sample.probabilities[i], 4));
  }
});
