"""Regression tests against the original thesis code.

The files in tests/golden/ were recorded by running the code at tag v1.1.0
(the thesis implementation) with fixed random seeds; the whole GBFS games
and searches.jsonl, at v1.7.2, before the search was optimized. These tests check that
the current code still produces exactly the same games, paths and
observations, so refactors cannot silently change the agents' behaviour.
"""

import contextlib
import hashlib
import io
import json
import random

import pytest
from pygame.math import Vector2

from snake_ai.agents import AGENTS
from snake_ai.game.constants import BLOCK
from snake_ai.rl.snake_env import SnakeEnv
from snake_ai.search.astar import AStar, AStarNode
from snake_ai.search.gbfs import GBFS, GBFSNode

from helpers import new_game, play, play_astar, read_golden


@pytest.mark.parametrize("seed", [1, 7, 42])
def test_astar_game_matches_thesis_code(seed):
    expected = read_golden(f"astar_seed{seed}.txt")
    actual = play_astar(seed, frames=len(expected))
    for frame, (exp, act) in enumerate(zip(expected, actual)):
        assert act == exp, f"first difference at frame {frame}"
    assert len(actual) == len(expected)


@pytest.mark.parametrize("seed", [2, 5])
def test_gbfs_game_matches_thesis_code(seed):
    """With a long snake, the paths depend on how GBFS orders nodes with the same h."""
    expected = read_golden(f"gbfs_seed{seed}.txt")
    assert play("gbfs", seed, frames=len(expected) + 1) == expected


@pytest.mark.parametrize("name", ["astar", "gbfs"])
def test_searches_match_thesis_code(name):
    """Same result (a path, None or GBFS's "END") and same nodes expanded, in the
    same order, from random positions with snakes of 30 to 70 blocks."""
    for line in read_golden("searches.jsonl"):
        case = json.loads(line)
        game = new_game(0)
        game.snake.body = [Vector2(x * BLOCK, y * BLOCK) for x, y in case["body"]]
        game.snake.head = game.snake.body[0]
        game.food.pos = Vector2(case["food"][0] * BLOCK, case["food"][1] * BLOCK)
        game.update_board()

        agent = AGENTS[name](AGENTS[name].node_class(game.board, game.snake, game.food))
        path = agent.search()
        cells = " ".join(f"{int(cell.x)},{int(cell.y)}" for cell in agent.expanded)
        assert {
            "path": path,
            "expanded": len(agent.expanded),
            "sha256": hashlib.sha256(cells.encode()).hexdigest()[:16],
        } == case[name]


def test_gbfs_paths_match_thesis_code():
    for line in read_golden("gbfs_paths.txt"):
        seed, expected_path = line.split()
        game = new_game(int(seed))
        with contextlib.redirect_stdout(io.StringIO()):
            path = GBFS(GBFSNode(game.board, game.snake, game.food)).search()
        assert ",".join(path) == expected_path, f"seed {seed}"


def greedy_action(obs, rng):
    """Simple policy that moves towards the food when it is safe, so that the
    recorded episodes include eating, growing and dying."""
    wanted = [
        a for a, f in [(2, obs[0]), (3, obs[1]), (0, obs[2]), (1, obs[3])] if f and obs[5 + a]
    ]
    safe = [a for a in range(4) if obs[5 + a]]
    return rng.choice(wanted or safe or [0])


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_env_episode_matches_thesis_code(seed):
    expected = read_golden(f"env_seed{seed}.txt")

    random.seed(seed)
    rng = random.Random(seed + 100)
    env = SnakeEnv()
    obs, _ = env.reset()
    actual = [" ".join(str(int(v)) for v in obs)]
    for _ in range(500):
        obs, reward, done, _, _ = env.step(greedy_action(obs, rng))
        actual.append(f"{' '.join(str(int(v)) for v in obs)} {reward} {int(done)}")
        if done:
            break

    assert actual == expected


@pytest.mark.parametrize("seed", [1, 7])
def test_advance_plays_the_same_game_as_step(seed):
    """`Game.advance` (used by the browser version, which reads events itself)
    is `step` without the events and the frame wait: same game, frame by frame."""
    expected = read_golden(f"astar_seed{seed}.txt")
    game = new_game(seed)
    agent = AStar(AStarNode(game.board, game.snake, game.food))
    for frame, line in enumerate(expected):
        over = game.advance(agent)
        head = game.snake.body[0]
        actual = (
            f"{game.score} {len(game.snake.body)} "
            f"{int(head.x)},{int(head.y)} {int(game.food.pos.x)},{int(game.food.pos.y)}"
        )
        assert actual == line, f"first difference at frame {frame}"
        if over:
            break
    assert frame == len(expected) - 1
