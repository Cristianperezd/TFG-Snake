# Full-board PPO on 10x10 Snake

Install the [rl extra](../README.md#run-it). The experiment runs separately from
the thesis commands. To evaluate the packaged policy and Safe A* headlessly:

```bash
python -m snake_ai.rl.board.evaluate
```

## Training

```bash
python -m snake_ai.rl.board.train --device cuda --seed 17 --updates 2000
```

This needs a CUDA build of PyTorch. Use `--device cpu` for a smaller smoke test
with `--updates 1 --directory models/smoke`. The reference run used Python 3.13,
PyTorch 2.9.1+cu128 and an RTX 4070 Ti. Different devices or library versions can
give different results.

[Config](../snake_ai/rl/board/train.py) sets the hyperparameters. Each update
uses 32 moves on 512 boards, then three passes with minibatches of 2,048.
The full run collects 32,768,000 moves. The log shows completed training games
and their mean score every ten updates. Every 100 updates and at the end,
`models/full/` gets a checkpoint with the update, config, weights and Adam state.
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

An apple earns +1, an ordinary move costs 0.005 and a collision or 300 moves
without eating costs 1 and ends the game. Filling the board earns the last apple.
The reward is for that move alone.

Nine planes show the head, apple, body, normalised timers, tail, and the signs and
normalised values of the horizontal and vertical distances to the apple from each
cell. Five 3x3 convolutional layers feed the features at the head and their board
averages to a shared layer with four action logits and one value estimate.
Training samples legal moves. Evaluation takes the most likely legal move and
records a trap when none is left.

## Evaluation

The benchmark runs the original Python game in a separate process, setting its
dimensions before Safe A* builds its neighbour tables. Both agents start each
game with the same seed and get the same 300-move limit between apples. Food
can diverge as their bodies occupy different cells. The score counts apples,
with a maximum of 97. The filled fraction includes the three starting cells.

The four checkpoints at updates 500, 1000, 1500 and 2000 averaged 60.07,
78.10, 81.00 and 81.13 apples on validation seeds 42000 through 42029.
The package includes the final checkpoint's 44,101 parameters (181 KB).
Training took 631 seconds on the reference GPU.

The default command runs 100 separate test games, seeds 90000 through 90099.
These seeds played no part in choosing the checkpoint.

| Agent | Mean | Min | Max | Mean filled | Wins | Trapped | No path | Move limit |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Full-board PPO | 82.82 | 13 | 97 | 85.82% | 70 | 28 | 0 | 2 |
| Safe A* | 95.98 | 93 | 97 | 98.98% | 46 | 0 | 26 | 28 |

PPO won more games but sometimes trapped itself early. Safe A* always ate at
least 93 apples and had a higher mean. A move limit counts as an unfinished game.
These results only describe the 10x10 board.
