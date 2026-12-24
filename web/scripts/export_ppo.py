"""Export the pretrained PPO policy for the web version, which runs it without PyTorch.

    pip install -e ".[rl]"
    python web/scripts/export_ppo.py

Writes the weights of the policy network to web/src/agents/policy.json, and to
tests/golden/ppo_policy.json some positions of a game with the action probabilities
that Stable Baselines 3 gives, so the web tests can check they are the same.
"""

import json
from pathlib import Path

from stable_baselines3.common.utils import set_random_seed

from snake_ai.game import constants
from snake_ai.rl import PRETRAINED_MODEL, import_ppo
from snake_ai.rl.snake_env import SnakeEnv

ROOT = Path(__file__).resolve().parents[2]
SAMPLES = 60


def cell(position):
    return int(position.y // constants.BLOCK * constants.GRID_COLS + position.x // constants.BLOCK)


def main():
    model = import_ppo().load(PRETRAINED_MODEL, device="cpu")
    policy = model.policy
    layers = [policy.mlp_extractor.policy_net[0], policy.mlp_extractor.policy_net[2]]
    layers.append(policy.action_net)
    weights = [
        {
            "weights": [[round(w, 6) for w in row] for row in layer.weight.tolist()],
            "bias": [round(b, 6) for b in layer.bias.tolist()],
        }
        for layer in layers
    ]
    path = ROOT / "web" / "src" / "agents" / "policy.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(weights, separators=(",", ":")) + "\n", newline="\n")

    set_random_seed(0)
    env = SnakeEnv()
    obs, _ = env.reset()
    samples, done, step = [], False, 0
    while not done and len(samples) < SAMPLES:
        if step % 10 == 0:
            distribution = policy.get_distribution(policy.obs_to_tensor(obs)[0]).distribution
            samples.append(
                {
                    "body": [cell(block) for block in env.snake.body],
                    "food": cell(env.food.pos),
                    "lastAction": int(obs[4]),
                    "observation": [int(value) for value in obs],
                    "probabilities": [round(p, 5) for p in distribution.probs[0].tolist()],
                }
            )
        action, _ = model.predict(obs)
        obs, _, done, _, _ = env.step(action)
        step += 1
    golden = ROOT / "tests" / "golden" / "ppo_policy.json"
    golden.write_text(json.dumps(samples, separators=(",", ":")) + "\n", newline="\n")
    print(f"{len(samples)} positions, up to {len(samples[-1]['body'])} blocks")


if __name__ == "__main__":
    main()
