import random
from pathlib import Path

from pygame.math import Vector2

from snake_ai.agents import make_agent
from snake_ai.game import constants
from snake_ai.game.game import Game

GOLDEN_DIR = Path(__file__).resolve().parent / "golden"


def new_game(seed):
    """New game with a fixed seed and no frame limit, so tests do not wait 1/30 s per frame."""
    random.seed(seed)
    return Game(fps=0)


def almost_fill_board(snake, food):
    """Leave `snake` one move to the left from filling the board, with `food` in the last
    free cell (the top left corner)."""
    # The first row is walked from the left, leaving the corner free
    cells = [(col, 0) for col in range(1, constants.GRID_COLS)]
    for row in range(1, constants.GRID_ROWS):
        cols = range(constants.GRID_COLS)
        cells += [(col, row) for col in (reversed(cols) if row % 2 else cols)]
    snake.body = [Vector2(x * constants.BLOCK, y * constants.BLOCK) for x, y in cells]
    snake.head = snake.body[0]
    snake.direction = "LEFT"
    food.pos = Vector2(0, 0)


def play(name, seed, frames):
    """Play `frames` frames with a search agent and return one line per frame:
    score, snake length, head position and food position."""
    game = new_game(seed)
    agent = make_agent(name, game)
    lines = []
    for _ in range(frames):
        game_over = game.step(agent)
        head = game.snake.body[0]
        lines.append(
            f"{game.score} {len(game.snake.body)} "
            f"{int(head.x)},{int(head.y)} {int(game.food.pos.x)},{int(game.food.pos.y)}"
        )
        if game_over:
            break
    return lines


def play_astar(seed, frames):
    return play("astar", seed, frames)


def read_golden(name):
    return (GOLDEN_DIR / name).read_text().splitlines()
