# How it works

**Game.** `Snake`, `Food` and `Game` implement the rules on a 500×500 px board with 20 px cells. `Game` keeps a 25×25 matrix of the board (empty / snake / food) so the agents can read the state. Drawing lives in `render.py`, shared by the game window and the RL environment: it only reads the state, so it never changes a game.

**Search agents.** Each search runs from the current state to the next apple. It simulates the snake's moves and returns the path, which the game then follows.

- `Node` stores the snake's cells, the food, the Manhattan-distance heuristic `h` and the path cost `g`. The occupied cells are also the bits of one integer, so checking a collision or an already visited board is cheap.
- `GBFSNode` orders nodes by `h` only. `AStarNode` orders them by `g + h`.
- `SearchAgent` holds the logic shared by both agents: path reconstruction and the state the game uses to follow the path.
- `AStar` also keeps the lowest cost that has reached each cell, and discards children that reach a cell with an equal or higher cost. This prunes redundant paths.
- `SafeAStar` (2.x) is an A\* that does not trap itself:
  - **Cost.** In the thesis `h` is in pixels and `g` in moves, so `h` weighs 20 times too much. Here both are in moves, and each step costs one more for every free cell around the new one, which keeps the snake along the walls and its own body.
  - **Time.** A cell taken by the body counts as free if the tail will have left it when the head arrives.
  - **Safety.** It only eats if there is still a way through free cells from the head to the tail. Otherwise it waits, with the move that leaves the longest way to the tail. After three laps without eating it takes the risk, so games always end.

**Reinforcement learning.** `SnakeEnv` wraps the game as a Gymnasium environment:

- 4 discrete actions (up, down, left, right).
- A 9-value observation: food left/right/up/down, the last action, and whether moving up/down/left/right is safe.
- Reward of +10 for each apple, accumulated over the episode, and −10 on death.

PPO is trained with Stable Baselines 3 (`MlpPolicy`).

The separate [10x10 PPO experiment](board-ppo.md) uses a convolutional network and trains on batches of full boards.

## Architecture

The code is a Python package, `snake_ai`, with three subpackages: `game`, `search` and `rl`. The command-line interface (`snake_ai.cli`) plays games with `Game` and a search agent (`snake-ai play`), or trains and evaluates PPO on `SnakeEnv` (`snake-ai train`, `snake-ai evaluate`).

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="architecture-dark.svg">
    <img src="architecture-light.svg" alt="Architecture: the snake-ai command plays games with Game, which asks SearchAgent (GBFS, A*) for paths, and trains and evaluates PPO on SnakeEnv, which reuses Snake and Food" width="760">
  </picture>
</p>

The original class diagram from the thesis (PlantUML) is available at [`v1.0.0`](https://github.com/Cristianperezd/TFG-Snake/tree/v1.0.0/Documentation).
