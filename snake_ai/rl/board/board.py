"""Batched Snake. Each occupied cell counts down to the move that frees it."""

import torch

SIZE = 10
CELLS = SIZE**2
START = SIZE // 2 * SIZE + SIZE // 2


def move_limit(size):
    return 3 * size**2  # moves without eating


LIMIT = move_limit(SIZE)


class Boards:
    def __init__(self, count, device, *, size=SIZE, loss_penalty=1.0):
        self.size = size
        self.area = size**2
        self.start = size // 2 * size + size // 2
        self.limit = move_limit(size)
        self.loss_penalty = loss_penalty
        self.cells = torch.arange(self.area, device=device)
        self.offset = torch.tensor([-self.size, self.size, -1, 1], device=device)
        self.initial = torch.zeros(self.area, dtype=torch.long, device=device)
        self.initial[self.start : self.start + self.size * 3 : self.size] = torch.arange(
            3, 0, -1, device=device
        )
        self.body = self.initial.expand(count, -1).clone()
        self.head = self.body.argmax(1)
        self.food = self.first_food()
        self.direction = torch.zeros_like(self.head)
        self.hunger = torch.zeros_like(self.head)
        self.length = torch.full_like(self.head, 3)

    def first_food(self):
        return torch.randint_like(self.head, self.size) * self.size + 1

    def moves(self):
        dest = self.head[:, None] + self.offset
        inside = (dest >= 0) & (dest < self.area)
        inside &= (dest % self.size - self.head[:, None] % self.size).abs() <= 1
        dest = dest.clamp(0, self.area - 1)
        return dest, inside & (self.body.gather(1, dest) <= 1)

    def observe(self):
        head = self.cells == self.head[:, None]
        food = self.cells == self.food[:, None]
        dx = self.food[:, None] % self.size - self.cells % self.size
        dy = self.food[:, None] // self.size - self.cells // self.size
        planes = (
            head,
            food,
            self.body > 0,
            self.body / self.area,
            self.body == 1,
            dx.sign(),
            dy.sign(),
            dx / self.size,
            dy / self.size,
        )
        return torch.stack(planes, 1).view(-1, len(planes), self.size, self.size)

    def step(self, action):
        """Return reward, terminal flags and pre-reset scores. Reset finished rows only."""
        dest, legal = self.moves()
        action = torch.where(action == (self.direction ^ 1), self.direction, action)
        head = dest.gather(1, action[:, None]).squeeze(1)
        crash = ~legal.gather(1, action[:, None]).squeeze(1)
        ate = (head == self.food) & ~crash
        length = self.length + ate
        hunger = torch.where(ate, 0, self.hunger + 1)
        lost = crash | (hunger >= self.limit)
        done = lost | (length == self.area)

        body = (self.body - (~ate).long()[:, None]).clamp_min_(0)
        body.scatter_(1, head[:, None], length[:, None])
        # The largest of independent uniform draws selects a uniform free cell.
        draws = torch.rand(body.shape, device=body.device)
        spawn = draws.masked_fill_(body > 0, -1).argmax(1)
        food = torch.where(ate, spawn, self.food)

        self.body = torch.where(done[:, None], self.initial, body)
        self.head = torch.where(done, self.start, head)
        self.direction = torch.where(done, 0, action)
        self.food = torch.where(done, self.first_food(), food)
        self.length = torch.where(done, 3, length)
        self.hunger = torch.where(done, 0, hunger)
        reward = torch.where(lost, -self.loss_penalty, torch.where(ate, 1.0, -0.005))
        return reward, done, length - 3
