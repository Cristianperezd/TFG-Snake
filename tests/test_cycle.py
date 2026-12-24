"""Tests for the Cycle agent: it always fills the board."""

import json
import random

import pytest

from snake_ai.agents import make_agent
from snake_ai.game.food import Food
from snake_ai.game.snake import Snake
from snake_ai.search import cycle as cycle_module
from snake_ai.search.cycle import CORNER, DIAGONAL, Cycle, first_cycle, shorten, start_cycle
from snake_ai.search.node import Node

from helpers import new_game, read_golden

COLS = cycle_module.COLS
CELLS = COLS * cycle_module.ROWS
MOVES = {"UP": -COLS, "DOWN": COLS, "LEFT": -1, "RIGHT": 1}


def assert_is_cycle(cycle):
    """It visits every cell once, but the corner or its diagonal, moving one cell at a time."""
    missing = set(range(CELLS)) - set(cycle)
    assert len(cycle) == CELLS - 1 and len(missing) == 1
    assert missing <= {CORNER, DIAGONAL}
    for cell, following in zip(cycle, cycle[1:] + cycle[:1]):
        distance = abs(cell // COLS - following // COLS) + abs(cell % COLS - following % COLS)
        assert distance == 1


def make_node(body, food):
    node = object.__new__(Node)
    node._set(tuple(body), 0, "UP", food, None, 1)
    return node


def follow(body, food, solution):
    """Move `body` along a solution, checking every move. Return the body after eating."""
    assert solution is not None
    for number, direction in enumerate(solution[1:], start=1):
        head = body[0] + MOVES[direction]
        assert 0 <= head < CELLS
        assert abs(head % COLS - body[0] % COLS) <= 1
        if number == len(solution) - 1:
            assert head == food and head not in body
            return [head, *body]
        assert head != food
        body = [head, *body[:-1]]
        assert head not in body[1:]
    raise AssertionError("empty path")


def play_cells(body, food, rng, agent=None):
    """Play until the board is full, without the game (much faster). Return the moves."""
    agent = agent or Cycle(make_node(body, food))
    moves = 0
    while True:
        agent.reset(make_node(body, food))
        solution = agent.search()
        body = follow(body, food, solution)
        moves += len(solution) - 1
        assert_is_cycle(agent.cycle)
        if len(body) == CELLS:
            return moves
        food = rng.choice(sorted(set(range(CELLS)) - set(body)))


def test_first_cycle_is_a_cycle():
    assert_is_cycle(first_cycle())


def test_the_start_of_a_game_fits_in_a_cycle():
    node = Node(None, Snake(), Food())
    cycle = start_cycle(node.body)
    assert_is_cycle(cycle)
    assert cycle[0] == node.body[0]
    assert (cycle[-1], cycle[-2]) == node.body[1:]


@pytest.mark.parametrize("length", [3, 100, 400])
def test_shorten_keeps_the_cycle_and_the_body_and_never_gets_longer(length):
    rng = random.Random(length)
    for _ in range(10):
        start = rng.randrange(CELLS - 1)
        cycle = first_cycle()
        cycle = cycle[start:] + cycle[:start]
        food = cycle[rng.randrange(1, CELLS - length)]
        shorter = shorten(cycle, length, food)
        assert_is_cycle(shorter)
        assert shorter[0] == cycle[0]
        assert shorter[-(length - 1) :] == cycle[-(length - 1) :]
        assert shorter.index(food) <= cycle.index(food)


def test_shorten_helps():
    cycle = first_cycle()
    food = cycle[500]
    assert shorten(cycle, 3, food).index(food) < 250


@pytest.mark.parametrize("seed", range(6))
def test_fills_the_board(seed):
    rng = random.Random(seed)
    body = Node(None, Snake(), Food()).body
    moves = play_cells(list(body), rng.randrange(cycle_module.ROWS) * COLS + 1, rng)
    assert moves < 60_000


@pytest.mark.parametrize("missing,used", [(CORNER, DIAGONAL), (DIAGONAL, CORNER)])
@pytest.mark.parametrize("length", [3, 50, 600, 622, 623, 624])
def test_food_in_the_cell_outside_the_cycle(missing, used, length):
    """Wherever the snake is, also on the cell that takes turns with the food."""
    cycle = [used if cell == DIAGONAL else cell for cell in first_cycle()]
    for start in {0, 1, 2, 300, CELLS - 4, CELLS - 3, CELLS - 2, length - 2, length - 1}:
        start %= CELLS - 1
        turned = cycle[start:] + cycle[:start]
        body = [turned[0], *turned[: -length if length < CELLS - 1 else 0 : -1]]
        assert len(body) == length
        agent = Cycle(make_node(body, missing))
        agent.cycle = turned
        solution = agent.search()
        body = follow(body, missing, solution)
        if len(body) < CELLS:
            assert_is_cycle(agent.cycle)
            assert agent.cycle[0] == missing


def test_plays_a_whole_game_and_wins():
    game = new_game(1)
    game.render = False
    agent = make_agent("cycle", game)
    while not game.advance(agent):
        pass
    assert game.end_reason == "board full"
    assert game.score == CELLS - 3


def test_a_snake_outside_the_starting_cycles_has_no_path():
    # A 2 x 2 square in the middle: no starting cycle turns twice there
    middle = 12 * COLS + 12
    body = [middle, middle + 1, middle + 1 + COLS, middle + COLS]
    assert Cycle(make_node(body, 0)).search() is None


def test_game_matches_the_recorded_one():
    """The web version (web/) checks its own Cycle agent against the same game."""
    expected = json.loads("".join(read_golden("cycle_seed1.json")))
    game = new_game(1)
    game.render = False
    agent = make_agent("cycle", game)
    moves = []
    while not game.advance(agent):
        moves.append(game.snake.direction[0])
    moves.append(game.snake.direction[0])
    assert "".join(moves) == expected["moves"]
