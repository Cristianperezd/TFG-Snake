"""Compare a board checkpoint with Safe A* in a fresh, headless process."""

import argparse
import os
import random
import statistics
from collections import Counter
from pathlib import Path

import torch

from snake_ai.game import Game, constants

from .board import CELLS, LIMIT, SIZE, Boards
from .train import Policy

PRETRAINED = Path(__file__).with_name("policy.pt")


def load_policy(path):
    policy = Policy()
    policy.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)["model"])
    return policy.eval()


def cell(pos):
    return int(pos.y // constants.BLOCK) * SIZE + int(pos.x // constants.BLOCK)


@torch.inference_mode()
def play(model, seed):
    from snake_ai.search import Node, SafeAStar

    random.seed(seed)
    game = Game(fps=0, render=False)
    if model is None:
        agent = SafeAStar(Node(game.board, game.snake, game.food))
    else:
        agent = None
        board = Boards(1, "cpu")
    hunger = 0
    while hunger < LIMIT:
        if model is not None:
            body = [cell(p) for p in game.snake.body]
            board.body.zero_()
            board.body[0, body] = torch.arange(len(body), 0, -1)
            board.head[0] = body[0]
            board.food[0] = cell(game.food.pos)
            legal = board.moves()[1]
            if not legal.any():
                return game.score, "trapped"
            dist, _ = model(board.observe(), legal)
            game.snake.direction = constants.DIRECTIONS[dist.mode.item()]
        before = game.score
        if game.advance(agent):
            return game.score, game.end_reason
        hunger = hunger + 1 if game.score == before else 0
    return game.score, "move limit"


def evaluate(model, seed, games):
    scores, reasons = zip(*(play(model, i) for i in range(seed, seed + games)))
    mean = statistics.mean(scores)
    print(
        f"Mean {mean:.2f}, min {min(scores)}, max {max(scores)}, filled {(mean + 3) / CELLS:.2%}",
        dict(Counter(reasons)),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "checkpoint",
        type=Path,
        nargs="?",
        default=PRETRAINED,
        help="training checkpoint (default: packaged 10x10 policy)",
    )
    parser.add_argument("--seed", type=int, default=90000)
    parser.add_argument("--games", type=int, default=100)
    args = parser.parse_args()
    if args.games < 1:
        parser.error("--games must be positive")

    # Search builds its neighbour tables at import time. Set the dimensions
    # only in this standalone benchmark before importing search.
    os.environ["SDL_VIDEODRIVER"] = "dummy"
    constants.GRID_ROWS = constants.GRID_COLS = SIZE
    constants.WIDTH = constants.HEIGHT = SIZE * constants.BLOCK
    torch.set_num_threads(1)
    print("PPO", end=" ")
    evaluate(load_policy(args.checkpoint), args.seed, args.games)
    print("Safe A*", end=" ")
    evaluate(None, args.seed, args.games)
