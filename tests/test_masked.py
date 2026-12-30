import pytest
from pygame.math import Vector2

from snake_ai.cli import parse_args
from snake_ai.game.snake import Snake
from snake_ai.rl.evaluate import legal_actions, masked_greedy


def test_mask_is_opt_in():
    assert not parse_args(["evaluate"]).masked_greedy
    assert parse_args(["evaluate"]).max_steps is None
    assert parse_args(["evaluate", "--masked-greedy"]).max_steps == 5000
    assert parse_args(["evaluate", "--masked-greedy", "--max-steps", "12"]).max_steps == 12


def test_corner_and_departing_tail():
    snake = Snake()
    snake.head = Vector2(0, 0)
    snake.body = [snake.head, Vector2(0, 20), Vector2(20, 20), Vector2(20, 0)]
    assert legal_actions(snake) == [3]
    snake.body.append(Vector2(40, 0))
    assert legal_actions(snake) == []
    assert masked_greedy(None, None, snake) == 0


def test_policy_chooses_highest_legal_logit():
    torch = pytest.importorskip("torch")

    class Policy:
        def obs_to_tensor(self, obs):
            return obs, False

        def get_distribution(self, tensor):
            self.distribution = torch.distributions.Categorical(logits=tensor)
            return self

    logits = torch.tensor([[1.0, 10.0, 3.0, 2.0]])
    assert masked_greedy(Policy(), logits, Snake()) == 2
