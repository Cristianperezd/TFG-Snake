# Full-board PPO on 10x10 and 15x15 Snake

Install the [rl extra](../README.md#run-it). The experiment runs separately from
the thesis commands. To evaluate the packaged policy and Safe A* headlessly:

```bash
python -m snake_ai.rl.board.evaluate
```

## Training

The packaged 10x10 policy has 44,101 parameters (181 KB). Training has two
stages. The first trains the original policy from scratch. The second loads its
weights, starts a fresh Adam optimiser and increases the cost of losing.

```bash
python -m snake_ai.rl.board.train --device cuda --seed 17 --updates 2000
python -m snake_ai.rl.board.train --device cuda --seed 17 --initial models/full/2000.pt --lr 0.0001 --loss-penalty 8 --updates 3000 --directory models/tuned
```

This needs a CUDA build of PyTorch. Use `--device cpu` for a smaller smoke test
with `--updates 1 --directory models/smoke`. The reference run used Python 3.13,
PyTorch 2.9.1+cu128 and an RTX 4070 Ti. Different devices or library versions can
give different results.

[Config](../snake_ai/rl/board/train.py) sets the hyperparameters. Each update
uses 32 moves on 512 boards, then three passes with minibatches of 2,048.
The two stages collect 32,768,000 and 49,152,000 moves. The log shows completed training games
and their mean score every ten updates. Every 100 updates and at the end,
the output directory gets a checkpoint with the update, config, weights and Adam state.
Use a new `--directory` to keep a previous run. To evaluate a checkpoint:

```bash
python -m snake_ai.rl.board.evaluate models/full/2000.pt --seed 42000 --games 30
```

## Rules and policy

Each row of the batch is an independent game. An occupied cell stores the number
of moves until the tail leaves it, assuming no further growth. A move decrements
these timers unless the snake eats. A timer of one is safe to enter. The first
apple starts in column two, and later apples are sampled uniformly on free cells.
Finished rows reset in place.

An apple earns +1 and an ordinary move costs 0.005. The game ends on a collision
or after 300 moves without eating on 10x10 (675 on 15x15).
A loss costs 1 by default and 8 during fine-tuning. Filling the board earns the last apple.
The reward is for that move alone.

Nine planes show the head, apple, body, normalised timers, tail, and the signs and
normalised values of the horizontal and vertical distances to the apple from each
cell. Five 3x3 convolutional layers feed the features at the head and their board
averages to a shared layer with four action logits and one value estimate.
Training samples legal moves. Evaluation takes the most likely legal move and
records a trap when none is left.

## Why the first policy got trapped

The original 10x10 agent averaged 82.82 apples on seeds 90000 through 90099.
To replay those games after the first training stage:

```bash
python -m snake_ai.rl.board.evaluate models/full/2000.pt --seed 90000 --diagnose
```

For each trap, `--diagnose` reports the snake length, zero-based apple row and
column, and the final number of consecutive positions without a path through
empty cells to the tail, including the trapped position. It also reports whether
that stretch started by eating. The diagnostic never changes the policy.

In 28 traps, lengths ranged from 16 to 91 (median 46), with 17 below half
the board. The apple was on the edge in 9 cases and inside in 19. Tail access
had been lost for 3 to 31 positions (median 9.5). Only 6 stretches began by
eating. The policy often closed its escape route several moves before the
collision. A moving tail can reopen a path, so this is a diagnostic of the
current position, not a proof of inevitable death.

## Choosing the 10x10 policy

All short runs started from the same first-stage weights with seed 17, a
learning rate of 0.0001 and 400 updates. Each change was tested separately
against continued training. Greedy evaluation used seeds 72000 through 72059.

| Run | Mean | Min | Wins | Traps |
|---|---:|---:|---:|---:|
| Original | 85.88 | 5 | 45 | 14 |
| Continued training | 82.92 | 5 | 44 | 16 |
| Longer credit assignment (`--gae-lambda 0.985` instead of 0.95) | 85.77 | 15 | 42 | 17 |
| Larger loss penalty (`--loss-penalty 8`) | 87.53 | 12 | 47 | 11 |

With the larger penalty, the 1000, 2000 and 3000 update checkpoints averaged
87.52, 87.88 and 93.20. The last one won 52 games and got trapped 5 times.
On a second validation set (83000 through 83149), it averaged 91.34 against
84.01 for the original, with 19 traps against 44. Both had a minimum of 18.

## Held-out games

The benchmark runs the original Python game in a separate process, setting
dimensions before Safe A* builds its neighbour tables. All agents start each
game with the same seed and move limit. Food can diverge as their bodies
occupy different cells. The filled fraction includes the three starting cells.
Early traps are those before half the board is full.

### 10x10 (97 apples possible, seeds 731000 through 731099)

| Agent | Mean | Min | Max | Mean filled | Wins | Traps (early) | No path | Limit |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Original PPO | 87.70 | 18 | 97 | 90.70% | 77 | 22 (10) | 0 | 1 |
| Tuned PPO | 90.06 | 16 | 97 | 93.06% | 83 | 16 (7) | 0 | 1 |
| Safe A* | 95.83 | 89 | 97 | 98.83% | 47 | 0 | 25 | 28 |

The improvement was smaller than in validation. The tuned agent got trapped
less often, but its worst game was two apples worse. Safe A* had the highest
mean and minimum.

### 15x15 (222 apples possible, seeds 732000 through 732099)

The same network can read a larger board because it pools features across
the board and at the head. To train from the packaged 10x10 weights:

```bash
python -m snake_ai.rl.board.train --device cuda --seed 17 --size 15 --initial snake_ai/rl/board/policy.pt --lr 0.0001 --loss-penalty 8 --updates 1500 --directory models/large
python -m snake_ai.rl.board.evaluate models/large/1500.pt --size 15 --seed 732000
```

On validation seeds 72000 through 72029, direct transfer averaged 71.67 apples.
After 500, 1000 and 1500 updates on 15x15, means were 128.33, 148.13 and
153.97. The last checkpoint was selected before the following 100 games.

| Agent | Mean | Min | Max | Mean filled | Wins | Traps (early) | No path | Limit |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Original 10x10 PPO | 63.99 | 13 | 220 | 29.77% | 0 | 98 (91) | 0 | 2 |
| Tuned 10x10 PPO | 73.34 | 12 | 221 | 33.93% | 0 | 97 (82) | 0 | 3 |
| Tuned on 15x15 | 143.86 | 22 | 222 | 65.27% | 10 | 76 (36) | 0 | 14 |
| Safe A* | 219.63 | 202 | 222 | 98.95% | 36 | 0 | 18 | 46 |

Direct transfer failed to finish a single board. Training on 15x15 helped,
but the agent still got trapped in 76 games. Only the tuned 10x10 weights
ship with the package. The three short runs and both fine-tuning runs took
about 72 minutes altogether, including pauses to share the GPU.
