"""Compare simultaneous tensor games with the rules used by the thesis."""

import random
import subprocess
import sys

import pytest
from pygame.math import Vector2

from snake_ai.game import constants
from snake_ai.rl import SnakeEnv

torch = pytest.importorskip("torch")

from snake_ai.rl.board.board import CELLS, LIMIT, SIZE, START, Boards  # noqa: E402
from snake_ai.rl.board.train import Config, Policy, train  # noqa: E402


@pytest.fixture
def small_board(monkeypatch, request):
    size = getattr(request, "param", SIZE)
    for name in ("GRID_ROWS", "GRID_COLS"):
        monkeypatch.setattr(constants, name, size)
    for name in ("WIDTH", "HEIGHT"):
        monkeypatch.setattr(constants, name, size * constants.BLOCK)


def point(cell):
    return Vector2(cell % constants.GRID_COLS, cell // constants.GRID_COLS) * constants.BLOCK


@pytest.mark.parametrize("small_board", [10, 15], indirect=True)
def test_parallel_games_match_snake_env(small_board):
    rng = random.Random(72)
    torch.manual_seed(33)
    env = Boards(8, "cpu", size=constants.GRID_COLS)
    games = [SnakeEnv() for _ in env.head]
    for game in games:
        game.reset()
    apples = deaths = 0
    for _ in range(120):
        actions = []
        for i, game in enumerate(games):
            game.food.pos = point(env.food[i].item())
            # Force regular growth and include illegal actions and reversals.
            if rng.random() < 0.3:
                dest, legal = env.moves()
                choices = legal[i].nonzero().flatten().tolist()
                if choices:
                    action = rng.choice(choices)
                    target = dest[i, action].item()
                    if env.body[i, target] == 0:
                        env.food[i] = target
                        game.food.pos = point(target)
                    actions.append(action)
                    continue
            actions.append(rng.randrange(4))

        rewards, done, scores = env.step(torch.tensor(actions))
        for i, (game, action) in enumerate(zip(games, actions)):
            before = game.score
            _, _, ended, _, _ = game.step(action)
            assert ended == done[i].item()
            assert scores[i] == game.score
            if ended:
                deaths += 1
                assert rewards[i] == -1
                game.reset()
                assert env.food[i] % env.size == 1
            elif game.score > before:
                apples += 1
                assert rewards[i] == 1
            else:
                assert rewards[i].item() == pytest.approx(-0.005)
                assert point(env.food[i].item()) == game.food.pos
            assert env.body[i, env.food[i]] == 0
            assert env.length[i] == len(game.snake.body)
            assert point(env.head[i].item()) == game.snake.head
            assert constants.DIRECTIONS[env.direction[i]] == game.snake.direction
            for age, pos in enumerate(reversed(game.snake.body), 1):
                assert point((env.body[i] == age).nonzero().item()) == pos
    assert apples > 100 and deaths > 10


def test_tail_entry_row_edges_and_timeout():
    env = Boards(2, "cpu")
    env.body[0].zero_()
    env.body[0, [0, 10, 11, 1]] = torch.arange(4, 0, -1)
    env.head[0] = 0
    env.food[0] = 8
    env.length[0] = 4
    env.hunger[1] = LIMIT - 1
    assert env.moves()[1][0].tolist() == [False, False, False, True]
    reward, done, _ = env.step(torch.tensor([3, 0]))
    assert done.tolist() == [False, True]
    assert reward[1] == -1
    assert env.head.tolist() == [1, START]
    assert env.body[0, 1] == 4
    assert env.hunger.tolist() == [1, 0]


def test_last_apple_matches_game(small_board):
    game = SnakeEnv()
    game.reset()
    path = []
    for row in range(SIZE):
        cells = list(range(row * SIZE, (row + 1) * SIZE))
        path.extend(cells[::-1] if row % 2 else cells)
    game.snake.body = [point(i) for i in path[1:]]
    game.snake.head = game.snake.body[0]
    game.snake.direction = "LEFT"
    game.food.pos = point(0)
    env = Boards(1, "cpu")
    env.body[0, path[1:]] = torch.arange(CELLS - 1, 0, -1)
    env.head[0], env.food[0], env.length[0], env.direction[0] = 1, 0, CELLS - 1, 2
    game.score = CELLS - 4
    assert game.step(2)[2] and game.snake.fills_board()
    reward, done, score = env.step(torch.tensor([2]))
    assert done.item() and score.item() == game.score == 97
    assert reward.item() == 1 and env.length.item() == 3


def test_training_checkpoint_and_mask(tmp_path):
    cfg = Config(updates=1, boards=4, steps=4, batch=8, epochs=1)
    train(cfg, "cpu", tmp_path)
    saved = torch.load(tmp_path / "1.pt", weights_only=True)
    assert saved["config"]["seed"] == cfg.seed
    assert saved["update"] == 1 and saved["optimizer"]["state"]
    policy = Policy()
    policy.load_state_dict(saved["model"])
    env = Boards(2, "cpu")
    legal = env.moves()[1]
    legal[1] = False
    dist, value = policy(env.observe(), legal)
    assert dist.probs[0, 1] == 0
    assert torch.isfinite(dist.probs).all() and torch.isfinite(value).all()

    # Search caches board geometry at import, so the benchmark runs in isolation.
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "snake_ai.rl.board.evaluate",
            str(tmp_path / "1.pt"),
            "--seed",
            "42000",
            "--games",
            "5",
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=45,
    )
    assert "PPO Mean" in result.stdout
    assert "Safe A* Mean 95.80, min 92, max 97" in result.stdout
    assert constants.GRID_COLS == 25


def test_packaged_policy():
    from snake_ai.rl.board.evaluate import PRETRAINED, load_policy

    policy = load_policy(PRETRAINED)
    assert PRETRAINED.stat().st_size < 200_000
    env = Boards(1, "cpu")
    env.food[0] = 51
    dist, value = policy(env.observe(), env.moves()[1])
    assert torch.isfinite(value).all()
    assert dist.probs[0, 1] == 0


def test_loss_penalty_only_affects_losses():
    env = Boards(3, "cpu", loss_penalty=8.0)
    env.hunger[0] = LIMIT - 1
    env.food[1] = START - SIZE
    reward, done, _ = env.step(torch.tensor([0, 0, 0]))
    assert done.tolist() == [True, False, False]
    assert reward.tolist() == pytest.approx([-8, 1, -0.005])


def test_fine_tuning_loads_weights_with_fresh_optimizer(tmp_path):
    source = Policy()
    initial = tmp_path / "weights.pt"
    torch.save({"model": source.state_dict()}, initial)
    # Zero learning rate isolates loading from the first optimizer step.
    cfg = Config(updates=1, boards=2, steps=2, batch=4, epochs=1, lr=0.0, gae_lambda=0.985)
    train(cfg, "cpu", tmp_path, initial)
    saved = torch.load(tmp_path / "1.pt", weights_only=True)
    assert saved["config"]["gae_lambda"] == 0.985
    assert all(torch.equal(saved["model"][k], v) for k, v in source.state_dict().items())


def test_large_board_observation_and_limit():
    env = Boards(2, "cpu", size=15)
    assert env.observe().shape == (2, 9, 15, 15)
    assert env.head.tolist() == [112, 112]
    env.hunger[:] = torch.tensor([673, 674])
    _, done, _ = env.step(torch.tensor([0, 0]))
    assert done.tolist() == [False, True]
    assert env.head.tolist() == [97, 112]
