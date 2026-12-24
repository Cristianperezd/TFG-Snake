import { PPO } from "./agents/ppo";
import { SafeAStar } from "./agents/safe-astar";
import { AStar, GBFS } from "./agents/search";
import type { Agent } from "./game";

export type PlayerId = "human" | "safe-astar" | "astar" | "gbfs" | "ppo";

export interface Player {
  id: PlayerId;
  name: string;
  description: string;
  /** Average score measured with the Python package (see the README). */
  average: number | null;
  /** Whether the agent has a path to show. PPO decides one move at a time. */
  plans: boolean;
  makeAgent: () => Agent | null;
}

export const PLAYERS: readonly Player[] = [
  {
    id: "human",
    name: "You",
    description: "Arrow keys, WASD or swipe",
    average: null,
    plans: false,
    makeAgent: () => null,
  },
  {
    id: "safe-astar",
    name: "Safe A*",
    description: "A* that keeps a way out",
    average: 618,
    plans: true,
    makeAgent: () => new SafeAStar(),
  },
  {
    id: "astar",
    name: "A*",
    description: "Search by distance and moves",
    average: 79,
    plans: true,
    makeAgent: () => new AStar(),
  },
  {
    id: "gbfs",
    name: "GBFS",
    description: "Search by distance to the apple",
    average: 45,
    plans: true,
    makeAgent: () => new GBFS(),
  },
  {
    id: "ppo",
    name: "PPO",
    description: "Network trained for 5M moves",
    average: 34,
    plans: false,
    makeAgent: () => new PPO(),
  },
];

export const AGENTS = PLAYERS.filter((player) => player.id !== "human");
export const playerById = (id: string) => PLAYERS.find((player) => player.id === id);
