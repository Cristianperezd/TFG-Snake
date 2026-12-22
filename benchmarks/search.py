"""Benchmark the search agents: how long each search for the next apple takes.

    python benchmarks/search.py                          # print the results
    python benchmarks/search.py --save before.json       # and save them
    python benchmarks/search.py --compare before.json    # speed-up against a saved run

The positions come from seeded A* games: one search per apple, with the snake
growing from 3 blocks until the game ends. Both agents search from the same
positions. Each search is repeated and its fastest time kept, which filters out
noise from other programs.

The fingerprint is a hash of every path found and every node expanded, in order.
If it is the same in two runs, the agents took exactly the same decisions.
"""

import argparse
import copy
import hashlib
import json
import os
import platform
import random
import statistics
import time
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

from snake_ai.agents import AGENTS, make_agent  # noqa: E402
from snake_ai.game.game import Game  # noqa: E402

AGENT_KEYS = ("astar", "gbfs")
LENGTHS = ((3, 24), (25, 49), (50, 74), (75, None))  # Snake length ranges in the table


def collect_positions(games):
    """(board, snake, food) before every search of A* games with seeds 1 to `games`."""
    positions = []
    for seed in range(1, games + 1):
        random.seed(seed)
        game = Game(fps=0, render=False)
        agent = make_agent("astar", game)
        over = False
        while not over:
            if agent.state == 0:
                positions.append(copy.deepcopy((game.board, game.snake, game.food)))
            over = game.advance(agent)
    return positions


def measure(name, positions, repeats):
    agent_class = AGENTS[name]
    digest = hashlib.sha256()
    searches = []
    for board, snake, food in positions:
        best = float("inf")
        for _ in range(repeats):
            start = time.perf_counter()
            agent = agent_class(agent_class.node_class(board, snake, food))
            path = agent.search()
            best = min(best, time.perf_counter() - start)
        expanded = [(int(cell.x), int(cell.y)) for cell in agent.expanded]
        digest.update(repr((path, expanded)).encode())
        searches.append({"length": len(snake.body), "nodes": len(expanded), "ms": best * 1000})
    return {"fingerprint": digest.hexdigest()[:16], "searches": searches}


def summary(searches):
    times = sorted(s["ms"] for s in searches)
    total = sum(times)
    return {
        "searches": len(times),
        "median": statistics.median(times),
        "p95": times[int(0.95 * (len(times) - 1))],
        "max": times[-1],
        "total": total / 1000,
        "nodes_s": sum(s["nodes"] for s in searches) / (total / 1000),
    }


def print_agent(name, result, before=None):
    print(f"\n{name}  (fingerprint {result['fingerprint']})")
    header = f"{'length':>8} {'searches':>8} {'median ms':>10} {'p95 ms':>9} {'max ms':>9}"
    header += f" {'total s':>8} {'nodes/s':>10}"
    print(header + (f" {'speed-up':>9}" if before else ""))
    for low, high in (*LENGTHS, (None, None)):

        def in_range(search, low=low, high=high):
            return (low or 0) <= search["length"] <= (high or float("inf"))

        rows = [s for s in result["searches"] if in_range(s)]
        if not rows:
            continue
        label = "all" if low is None else f"{low}-{high}" if high else f"{low}+"
        row = summary(rows)
        line = f"{label:>8} {row['searches']:>8} {row['median']:>10.3f} {row['p95']:>9.2f}"
        line += f" {row['max']:>9.2f} {row['total']:>8.2f} {row['nodes_s']:>10,.0f}"
        if before:
            old = [s for s in before["searches"] if in_range(s)]
            line += f" {summary(old)['total'] / row['total']:>8.1f}x" if old else ""
        print(line)
    if before:
        same = before["fingerprint"] == result["fingerprint"]
        print("Same decisions as before." if same else "WARNING: the decisions have changed.")


def main():
    parser = argparse.ArgumentParser(description="Benchmark the search agents.")
    parser.add_argument("--games", type=int, default=3, help="A* games to take positions from")
    parser.add_argument("--repeats", type=int, default=3, help="times each search is run")
    parser.add_argument("--save", type=Path, metavar="JSON", help="save the results")
    parser.add_argument("--compare", type=Path, metavar="JSON", help="compare with a saved run")
    args = parser.parse_args()
    if args.games < 1 or args.repeats < 1:
        parser.error("--games and --repeats must be at least 1")

    before = json.loads(args.compare.read_text()) if args.compare else None
    if before and before["games"] != args.games:
        parser.error(f"{args.compare} was saved with --games {before['games']}")

    positions = collect_positions(args.games)
    python = platform.python_version()
    print(f"Python {python}, {len(positions)} positions, {args.games} games", flush=True)
    results = {"games": args.games, "agents": {}}
    for name in AGENT_KEYS:
        results["agents"][name] = measure(name, positions, args.repeats)
        print_agent(name, results["agents"][name], before and before["agents"][name])
    if args.save:
        args.save.write_text(json.dumps(results))


if __name__ == "__main__":
    main()
