# Using the command line

[Installation](../README.md#run-it) is in the README.

## `snake-ai play`

`snake-ai play` runs the game. By default the A\* agent plays one game in a window at 30 FPS. A side panel shows the agent, score, length, game number, best score, average so far and FPS.

| Command | What it does |
|---|---|
| `snake-ai play` | The A\* agent plays one game. |
| `snake-ai play --agent gbfs --games 5` | The GBFS agent plays five games in a row. |
| `snake-ai play --agent safe-astar --fps 0` | The Safe A\* agent plays, with no frame limit. |
| `snake-ai play --agent human` | You play with the arrow keys. |
| `snake-ai play --games 50 --headless` | Runs the thesis evaluation: 50 games without a window, as fast as possible. The thesis runs were not seeded, so the exact scores vary from run to run. |
| `snake-ai play --games 50 --headless --seed 1` | The same, with fixed food positions, so the run can be repeated exactly. |
| `snake-ai play --show-path` | Also draws the path the agent plans to the apple and, lightly, the cells its search explored. |
| `snake-ai play --headless --seed 1 --max-steps 750 --show-path --record demo.gif --record-every 2 --record-scale 0.6` | Saves a game as a GIF without opening a window (how `docs/astar-demo.gif` was made; needs the `record` extra). |

| Option | Default | Description |
|---|---|---|
| `--agent {human,gbfs,astar,safe-astar}` | `astar` | Who plays. |
| `--games N` | `1` | Number of games. The thesis results use 50. |
| `--fps N` | `30` | Frame rate of the window (`0` = no limit). |
| `--seed N` | none | Random seed for the food positions. |
| `--headless` | off | No window and no frame limit, for fast evaluation. Not available for `human`. |
| `--max-steps N` | none | Stop a game after N frames. |
| `--show-path` | off | Draw the search agent's planned path and explored cells. Not available for `human`. |
| `--game-over-delay S` | `1.5` | Seconds the game-over message stays on screen between games. Skipped with `--headless` or `--fps 0`. |
| `--record PATH` | none | Save the run as an animated GIF (`record` extra). Works with `--headless`. |
| `--record-every N`, `--record-scale F` | `1`, `1.0` | Keep one frame in N and resize the frames, for smaller GIFs. |

After each game it prints the score and why the game ended (`collision`, `no path` when the agent cannot reach the food, `board full` when the snake fills the board and wins, or `step limit`), and at the end the mean, min and max scores. In the window, **Space** pauses and resumes, and **Esc** or closing the window stops the run. None of this changes the games: a run with a window, `--show-path` or `--record` gives the same scores as `--headless`.

## `snake-ai train` and `snake-ai evaluate`: PPO

Training and evaluation need Stable Baselines 3 (PyTorch) and TensorBoard: install the `rl` extra (`pip install -e ".[rl]"`).

**Try the pretrained agent.** A PPO agent trained with the thesis configuration ships with the package (`snake_ai/rl/pretrained/ppo_snake.zip`, ~150 KB), so this is enough:

```bash
pip install -e ".[rl]"
snake-ai evaluate                                    # 50 episodes in a window
snake-ai evaluate --episodes 50 --no-render --seed 0 # the evaluation below, without a window
```

<p align="center">
  <img src="ppo-demo.gif" alt="The pretrained PPO agent playing Snake" width="420">
</p>

**Train your own.**

| Command | What it does |
|---|---|
| `snake-ai train` | Trains a PPO agent for ~5M steps, as in the thesis. Checkpoints go to `models/<run>/` every 10,000 steps and TensorBoard logs to `logs/<run>/`. |
| `snake-ai train --timesteps 200000 --run-name quick --seed 0` | A shorter, seeded run in `models/quick/`. |
| `snake-ai evaluate models/quick/200000.zip` | Plays 50 episodes with a checkpoint in a window and prints score statistics. |
| `snake-ai evaluate models/quick/200000.zip --episodes 10 --no-render --max-steps 5000` | The same without a window, truncating episodes that run too long. |

`snake-ai train` options: `--timesteps`, `--checkpoint-freq`, `--run-name`, `--models-dir`, `--logs-dir`, `--seed`. `snake-ai evaluate` options: `MODEL` (default: the pretrained agent), `--episodes`, `--render` / `--no-render`, `--seed`, `--max-steps`, `--game-over-delay`, and `--record PATH` (with `--record-every`, `--record-scale`), which also works with `--no-render`: `snake-ai evaluate --episodes 1 --no-render --seed 0 --record ppo.gif --record-every 3 --record-scale 0.6` made `docs/ppo-demo.gif`. The window has the same keys as `snake-ai play`. Run any command with `--help` for details.

Known quirk (kept in 1.x): training saves a checkpoint every `--checkpoint-freq` steps by calling PPO in chunks, and PPO always collects whole rollouts of 2,048 steps. Each 10,000-step chunk therefore runs 10,240 steps, and the default run does 5,109,760 steps instead of 4,990,000. The checkpoint names use the nominal counts.

**Results of the pretrained agent.** The shipped model is the final checkpoint of one run of `snake-ai train --seed 0` (5,109,760 steps, Stable Baselines 3 2.9.2, PyTorch 2.15 on CPU, 1 h 47 min). It was not picked among several runs or checkpoints. 50 episodes per evaluation seed, with `snake-ai evaluate --episodes 50 --no-render --seed N`:

| Agent | Mean, seed 0 | Mean, seed 1 | Mean, seed 2 | All 150 episodes: mean (min – max) |
|---|---:|---:|---:|---:|
| Pretrained agent, final checkpoint (~5.1M steps) | 34.52 | 32.72 | 35.06 | **34.10** (1 – 70) |
| Same run, `990000.zip` checkpoint (~1M steps) | 21.38 | 22.36 | 23.42 | 22.39 (1 – 59) |
| Thesis, PPO v2 (unseeded, 50 episodes) | | | | 20.90 (3 – 42) |

The final checkpoint scores clearly higher than the thesis. A likely reason: the thesis evaluation script (`load_models.py` at [`v1.0.0`](https://github.com/Cristianperezd/TFG-Snake/tree/v1.0.0)) loaded the `990000.zip` checkpoint of its runs (all its model paths point to that file), not the last one, and the same checkpoint of this run scores 22.39, close to the thesis' 20.90. The rest of the gap can come from the random seeds (the thesis runs were not seeded) and newer library versions. The agent is still far below A\* (78.34): its 9-value observation only says whether the next cell in each direction is safe, so it cannot plan around its own body.

**The environment.** `SnakeEnv` follows the Gymnasium API (`gymnasium.utils.env_checker.check_env` passes) and is registered as `SnakeAI-v0`:

```python
import gymnasium as gym
import snake_ai.rl  # registers SnakeAI-v0

env = gym.make("SnakeAI-v0", render_mode="rgb_array")
obs, info = env.reset(seed=0)
obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
frame = env.render()  # 500x500x3 uint8 array of the board, no window needed
```

- `render_mode`: `None` (default, no drawing), `"human"` (a window, updated every step) or `"rgb_array"` (`render()` returns the frame).
- `max_episode_steps`: truncate episodes after this many steps (`truncated=True`). The default, `None`, never truncates, as in the thesis. `gym.make(..., max_episode_steps=N)` does the same through Gymnasium's `TimeLimit` wrapper.
- Seeding: the food positions use Python's `random` module, as in the thesis. `reset(seed=n)` seeds it, so seeded episodes are reproducible; `reset()` without a seed leaves it untouched, which keeps the thesis behaviour (and the regression tests) unchanged.

### Masked greedy play

```bash
snake-ai evaluate --masked-greedy --no-render --episodes 100 --seed 73129
```

This uses the same checkpoint and observations. It picks the most likely move
among those that avoid an immediate collision, including moving into the departing
tail. If no move is legal, the snake continues straight and crashes. A deterministic
policy can loop, so this mode defaults to 5,000 moves per episode. Override that
with `--max-steps`. Without `--masked-greedy`, evaluation still samples as in the thesis.

On the 25x25 board the command above averaged 49.14 apples (11 to 80), filling
8.34% of the board including the three starting cells. The snake trapped itself
94 times and reached the step limit 6 times. The mask only looks one move ahead.
