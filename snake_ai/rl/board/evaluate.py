"""Compare a board checkpoint with Safe A* in a fresh, headless process."""

import argparse
import os
import random
import statistics
from collections import Counter
from pathlib import Path

import torch

from snake_ai.game import Game, constants

from .board import SIZE, Boards, move_limit
from .train import Policy

PRETRAINED = Path(__file__).with_name("policy.pt")


def load_policy(path):
    policy = Policy()
    policy.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)["model"])
    return policy.eval()


def cell(pos):
    return int(pos.y // constants.BLOCK) * constants.GRID_COLS + int(pos.x // constants.BLOCK)


@torch.inference_mode()
def play(model, seed, diagnose=False):
    from snake_ai.search import Node, SafeAStar

    if diagnose:
        from snake_ai.search.safe_astar import has_way_out

        disconnected = 0
        previous_length = 3
        lost_on_apple = False

    random.seed(seed)
    game = Game(fps=0, render=False)
    if model is None:
        agent = SafeAStar(Node(game.board, game.snake, game.food))
    else:
        agent = None
        board = Boards(1, "cpu", size=constants.GRID_COLS)
    hunger = 0
    limit = move_limit(constants.GRID_COLS)
    while hunger < limit:
        if model is not None:
            body = [cell(p) for p in game.snake.body]
            board.body.zero_()
            board.body[0, body] = torch.arange(len(body), 0, -1)
            board.head[0] = body[0]
            board.food[0] = cell(game.food.pos)
            legal = board.moves()[1]
            if diagnose:
                if has_way_out(body):
                    disconnected = 0
                else:
                    if disconnected == 0:
                        lost_on_apple = len(body) > previous_length
                    disconnected += 1
                previous_length = len(body)
            if not legal.any():
                if diagnose:
                    print(
                        f"seed={seed} length={len(body)} "
                        f"apple_row_col={divmod(cell(game.food.pos), board.size)} "
                        f"disconnected={disconnected} lost_on_apple={lost_on_apple}"
                    )
                return game.score, "trapped"
            dist, _ = model(board.observe(), legal)
            game.snake.direction = constants.DIRECTIONS[dist.mode.item()]
        before = game.score
        if game.advance(agent):
            return game.score, game.end_reason
        hunger = hunger + 1 if game.score == before else 0
    return game.score, "move limit"


def evaluate(model, seed, games, diagnose=False):
    scores, reasons = zip(*(play(model, i, diagnose) for i in range(seed, seed + games)))
    mean = statistics.mean(scores)
    filled = (mean + 3) / constants.GRID_COLS**2
    early = sum(
        reason == "trapped" and score + 3 < constants.GRID_COLS**2 / 2
        for score, reason in zip(scores, reasons)
    )
    print(
        f"Mean {mean:.2f}, min {min(scores)}, max {max(scores)}, filled {filled:.2%}",
        dict(Counter(reasons)),
        f"traps before half full: {early}",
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
    parser.add_argument("--size", type=int, choices=(10, 15), default=SIZE)
    parser.add_argument("--seed", type=int, default=731000)
    parser.add_argument("--games", type=int, default=100)
    parser.add_argument(
        "--diagnose", action="store_true", help="show tail access and food at traps"
    )
    args = parser.parse_args()
    if args.games < 1:
        parser.error("--games must be positive")

    # Search builds its neighbour tables at import time. Set the dimensions
    # only in this standalone benchmark before importing search.
    os.environ["SDL_VIDEODRIVER"] = "dummy"
    constants.GRID_ROWS = constants.GRID_COLS = args.size
    constants.WIDTH = constants.HEIGHT = args.size * constants.BLOCK
    torch.set_num_threads(1)
    print("PPO", end="\n" if args.diagnose else " ")
    evaluate(load_policy(args.checkpoint), args.seed, args.games, args.diagnose)
    print("Safe A*", end=" ")
    evaluate(None, args.seed, args.games)
