"""Tests for the Safe A* agent."""

import json
import random

import pytest

from snake_ai.agents import make_agent
from snake_ai.search.node import Node
from snake_ai.search.safe_astar import (
    CELLS,
    COLS,
    NEIGHBOURS,
    PATIENCE,
    SafeAStar,
    distances,
    has_way_out,
)

from helpers import new_game, read_golden

MOVES = {"UP": -COLS, "DOWN": COLS, "LEFT": -1, "RIGHT": 1}
EVERY_CELL = (1 << CELLS) - 1


def make_node(body, food):
    node = object.__new__(Node)
    node._set(tuple(body), 0, "UP", food, None, 1)
    return node


def play_cells(seed, until):
    """Play with cell numbers, without the game, checking every move. Yield the
    agent, the body and whether it has just eaten, after every search."""
    rng = random.Random(seed)
    body, food = [312, 337, 362], rng.randrange(COLS) * COLS + 1
    agent = SafeAStar(make_node(body, food))
    while len(body) < until:
        agent.reset(make_node(body, food))
        solution = agent.search()
        assert solution is not None
        for direction in solution[1:]:
            head = body[0] + MOVES[direction]
            assert head in NEIGHBOURS[body[0]]
            eats = head == food
            body = [head, *body] if eats else [head, *body[:-1]]
            assert head not in body[1:]
        if eats:
            food = rng.choice(sorted(set(range(CELLS)) - set(body)))
        yield agent, body, eats


def test_distances():
    # Down the first column: a wall of taken cells is in the way
    wall = sum(1 << (5 * COLS + col) for col in range(COLS - 1))
    assert distances(0, [3, 2 * COLS], EVERY_CELL) == {3: 3, 2 * COLS: 2}
    around = 10 + 2 * (COLS - 1)
    assert distances(0, [10 * COLS], EVERY_CELL & ~wall) == {10 * COLS: around}
    assert distances(0, [10 * COLS], (1 << 5 * COLS) - 1) == {}


def test_has_way_out():
    # The head in the corner, closed in by the body, with the tail away or next to it
    assert not has_way_out([0, 1, 2, COLS + 2, COLS + 1, COLS, 2 * COLS])
    assert has_way_out([0, 1, COLS + 1, COLS])


@pytest.mark.parametrize("seed", range(4))
def test_never_gets_trapped_while_it_is_careful(seed):
    """After every search there is a way to the tail, up to 500 blocks."""
    for agent, body, _ in play_cells(seed, until=500):
        assert has_way_out(body)
        assert agent.waited <= PATIENCE * len(body)


def test_does_not_eat_an_apple_that_would_trap_it():
    # The apple is at the end of a corridor of one cell, along the top wall
    below = [COLS + col for col in range(6)]
    body = [5, *reversed(below), *(2 * COLS + col for col in range(6))]
    agent = SafeAStar(make_node(body, 0))
    assert agent.find_path(body, 0) == [4, 3, 2, 1, 0]
    assert agent.search() == ["UP", "RIGHT"]
    assert agent.waited == 1
    # After waiting for too long it goes for it
    agent.waited = PATIENCE * len(body) + 1
    assert agent.search() == ["UP", "LEFT", "LEFT", "LEFT", "LEFT", "LEFT"]


def test_paths_go_through_cells_the_body_will_have_left():
    # The body closes the whole row below the head, but the tail leaves in time
    body = [9 * COLS, *(10 * COLS + col for col in range(COLS))]
    food = 12 * COLS
    path = SafeAStar(make_node(body, food)).find_path(body, food)
    assert path is not None
    crossing = next(i for i, cell in enumerate(path, start=1) if cell in body)
    assert crossing >= len(body) - body.index(path[crossing - 1])


def test_no_safe_move_ends_the_search():
    body = [0, 1, 2, COLS + 2, COLS + 1, COLS, 2 * COLS]
    assert SafeAStar(make_node(body, CELLS - 1)).search() is None


def test_game_matches_the_recorded_one():
    """The web version (web/) checks its own Safe A* against the same game."""
    expected = json.loads("".join(read_golden("safe_astar_seed1.json")))
    game = new_game(1)
    game.render = False
    agent = make_agent("safe-astar", game)
    moves = []
    while not game.advance(agent):
        moves.append(game.snake.direction[0])
    assert "".join(moves) == expected["moves"]
    assert game.score == expected["score"] > 600
    assert game.end_reason == expected["end"]


def test_the_planned_path_of_a_game_is_drawn():
    game = new_game(1)
    game.show_path = True
    agent = make_agent("safe-astar", game)
    game.step(agent)
    path, explored = game.search_overlay()
    assert path[-1] == game.food.pos
    assert explored
