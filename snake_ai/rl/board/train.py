"""Train a masked convolutional PPO policy on square Snake boards."""

import argparse
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch import nn
from torch.distributions import Categorical

from .board import SIZE, Boards


@dataclass
class Config:
    size: int = SIZE
    seed: int = 17
    updates: int = 2000
    boards: int = 512
    steps: int = 32
    batch: int = 2048
    epochs: int = 3
    lr: float = 0.0007
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip: float = 0.2
    entropy: float = 0.01
    loss_penalty: float = 1.0


class Policy(nn.Module):
    def __init__(self):
        super().__init__()
        layers = []
        for channels in (9, 32, 32, 32, 32):
            layers.extend([nn.Conv2d(channels, 32, 3, padding=1), nn.ReLU()])
        self.features = nn.Sequential(*layers)
        self.output = nn.Sequential(nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 5))

    def forward(self, obs, legal):
        # Read the features at the head, sharing the same filters at every position.
        features = self.features(obs)
        local = (features * obs[:, :1]).sum((2, 3))
        global_view = features.mean((2, 3))
        out = self.output(torch.cat((local, global_view), 1))
        # When trapped, all four choices end the game. Keep finite logits.
        logits = out[:, :4].masked_fill(~legal & legal.any(1, keepdim=True), -torch.inf)
        return Categorical(logits=logits, validate_args=False), out[:, 4]


@torch.no_grad()
def rollout(env, model, cfg):
    rows = []
    for _ in range(cfg.steps):
        obs = env.observe()
        legal = env.moves()[1]
        dist, value = model(obs, legal)
        action = dist.sample()
        reward, done, score = env.step(action)
        rows.append((obs, legal, action, dist.log_prob(action), value, reward, done, score))

    obs, legal, action, logp, value, reward, done, score = map(torch.stack, zip(*rows))
    _, following = model(env.observe(), env.moves()[1])
    advantage = torch.empty_like(value)
    running = 0
    for i in reversed(range(cfg.steps)):
        discount = cfg.gamma * (~done[i])
        delta = reward[i] + discount * following - value[i]
        running = delta + discount * cfg.gae_lambda * running
        advantage[i] = running
        following = value[i]
    returns = advantage + value
    advantage = (advantage - advantage.mean()) / (advantage.std() + 1e-8)
    data = (obs, legal, action, logp, returns, advantage)
    return [x.flatten(0, 1) for x in data], (score * done).sum(), done.sum()


def train(cfg, device, directory, initial=None):
    torch.manual_seed(cfg.seed)
    torch.backends.cudnn.deterministic = True
    torch.set_float32_matmul_precision("high")
    env = Boards(cfg.boards, device, size=cfg.size, loss_penalty=cfg.loss_penalty)
    model = Policy().to(device)
    if initial is not None:
        model.load_state_dict(torch.load(initial, map_location=device, weights_only=True)["model"])
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    directory.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    total = games = 0
    for update in range(1, cfg.updates + 1):
        data, score, finished = rollout(env, model, cfg)
        total, games = total + score, games + finished
        optimizer.param_groups[0]["lr"] = cfg.lr * (1 - 0.9 * (update - 1) / cfg.updates)
        for _ in range(cfg.epochs):
            order = torch.randperm(cfg.steps * cfg.boards, device=device)
            for batch in order.split(cfg.batch):
                obs, legal, action, old, target, adv = (x[batch] for x in data)
                dist, value = model(obs, legal)
                ratio = (dist.log_prob(action) - old).exp()
                clipped = ratio.clamp(1 - cfg.clip, 1 + cfg.clip)
                actor = -torch.minimum(adv * ratio, adv * clipped).mean()
                critic = (value - target).square().mean()
                loss = actor + 0.5 * critic - cfg.entropy * dist.entropy().mean()
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                optimizer.step()

        if update % 10 == 0 or update == cfg.updates:
            print(
                update,
                f"{time.monotonic() - start:.1f}s",
                "games",
                games.item(),
                "mean",
                round(total.item() / max(1, games.item()), 2),
                flush=True,
            )
            total = games = 0
        if update % 100 == 0 or update == cfg.updates:
            torch.save(
                dict(
                    config=asdict(cfg),
                    update=update,
                    model=model.state_dict(),
                    optimizer=optimizer.state_dict(),
                ),
                directory / f"{update}.pt",
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--directory", type=Path, default=Path("models/full"))
    parser.add_argument("--size", type=int, choices=(10, 15), default=SIZE)
    parser.add_argument("--seed", type=int, default=Config.seed)
    parser.add_argument("--updates", type=int, default=Config.updates)
    parser.add_argument(
        "--initial", type=Path, help="start from these weights with fresh Adam state"
    )
    parser.add_argument("--lr", type=float, default=Config.lr)
    parser.add_argument("--gae-lambda", type=float, default=Config.gae_lambda)
    parser.add_argument("--loss-penalty", type=float, default=Config.loss_penalty)
    args = parser.parse_args()
    if args.updates < 1:
        parser.error("--updates must be positive")
    if not 0 <= args.gae_lambda <= 1:
        parser.error("--gae-lambda must be between 0 and 1")
    if not args.lr > 0 or not args.loss_penalty > 0:
        parser.error("--lr and --loss-penalty must be positive")
    cfg = Config(
        size=args.size,
        seed=args.seed,
        updates=args.updates,
        lr=args.lr,
        gae_lambda=args.gae_lambda,
        loss_penalty=args.loss_penalty,
    )
    train(cfg, args.device, args.directory, args.initial)
