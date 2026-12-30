"""Batched Snake. Each occupied cell counts down to the move that frees it."""

import torch

SIZE = 10
CELLS = SIZE**2
START = SIZE // 2 * SIZE + SIZE // 2
LIMIT = 3 * CELLS  # moves without eating


class Boards:
    def __init__(self, count, device):
        self.cells = torch.arange(CELLS, device=device)
        self.offset = torch.tensor([-SIZE, SIZE, -1, 1], device=device)
        self.initial = torch.zeros(CELLS, dtype=torch.long, device=device)
        self.initial[START : START + SIZE * 3 : SIZE] = torch.arange(3, 0, -1, device=device)
        self.body = self.initial.expand(count, -1).clone()
        self.head = self.body.argmax(1)
        self.food = self.first_food()
        self.direction = torch.zeros_like(self.head)
        self.hunger = torch.zeros_like(self.head)
        self.length = torch.full_like(self.head, 3)

    def first_food(self):
        return torch.randint_like(self.head, SIZE) * SIZE + 1

    def moves(self):
        dest = self.head[:, None] + self.offset
        inside = (dest >= 0) & (dest < CELLS)
        inside &= (dest % SIZE - self.head[:, None] % SIZE).abs() <= 1
        dest = dest.clamp(0, CELLS - 1)
        return dest, inside & (self.body.gather(1, dest) <= 1)

    def observe(self):
        head = self.cells == self.head[:, None]
        food = self.cells == self.food[:, None]
        dx = self.food[:, None] % SIZE - self.cells % SIZE
        dy = self.food[:, None] // SIZE - self.cells // SIZE
        planes = (
            head,
            food,
            self.body > 0,
            self.body / CELLS,
            self.body == 1,
            dx.sign(),
            dy.sign(),
            dx / SIZE,
            dy / SIZE,
        )
        return torch.stack(planes, 1).view(-1, len(planes), SIZE, SIZE)

    def step(self, action):
        """Return reward, terminal flags and pre-reset scores. Reset finished rows only."""
        dest, legal = self.moves()
        action = torch.where(action == (self.direction ^ 1), self.direction, action)
        head = dest.gather(1, action[:, None]).squeeze(1)
        crash = ~legal.gather(1, action[:, None]).squeeze(1)
        ate = (head == self.food) & ~crash
        length = self.length + ate
        hunger = torch.where(ate, 0, self.hunger + 1)
        lost = crash | (hunger >= LIMIT)
        done = lost | (length == CELLS)

        body = (self.body - (~ate).long()[:, None]).clamp_min_(0)
        body.scatter_(1, head[:, None], length[:, None])
        # The largest of independent uniform draws selects a uniform free cell.
        draws = torch.rand(body.shape, device=body.device)
        spawn = draws.masked_fill_(body > 0, -1).argmax(1)
        food = torch.where(ate, spawn, self.food)

        self.body = torch.where(done[:, None], self.initial, body)
        self.head = torch.where(done, START, head)
        self.direction = torch.where(done, 0, action)
        self.food = torch.where(done, self.first_food(), food)
        self.length = torch.where(done, 3, length)
        self.hunger = torch.where(done, 0, hunger)
        reward = torch.where(lost, -1.0, torch.where(ate, 1.0, -0.005))
        return reward, done, length - 3
