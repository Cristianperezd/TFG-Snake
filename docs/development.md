# Development

## Tests

```bash
pip install -e ".[test,record]"   # no PyTorch needed
pytest
ruff check && ruff format --check
```

- **Regression tests** replay A\* games, GBFS searches and RL environment episodes with fixed random seeds, and compare them frame by frame with traces recorded from the original thesis code (`tests/golden/`, generated at `v1.1.0`, and the whole GBFS games and the single searches, with their expanded nodes, at `v1.7.2`). Any change to the agents' behaviour makes them fail.
- **Unit tests** cover the Safe A\* agent (it always keeps a way to its tail), movement, collisions, food respawning, path validity, the environment's observations and rewards, its Gymnasium API (`check_env`, seeding, truncation, render modes, `gymnasium.make`), how games end, the command-line options and the `snake-ai` entry point, and the drawing: frames, the search overlay, pause and game-over messages, and GIF recording, including that none of them changes a game. One test plays the pretrained agent; it is skipped when Stable Baselines 3 is not installed, as on CI.

They run automatically on every push and pull request with GitHub Actions, on Python 3.10 to 3.13, together with [Ruff](https://github.com/astral-sh/ruff) for linting and formatting (configured in `pyproject.toml`).

## Web version

The [web version](https://cristianperezd.github.io/TFG-Snake/) (`web/`) is written in TypeScript and draws on a canvas. The game and the four agents are ports of the Python ones, so the page does not need to download a Python runtime. PPO runs there too: its network is small (two layers of 64 neurons), so its weights are exported to a 48 KB file.

| Key | Action |
|---|---|
| Arrow keys, **WASD** or swipe | Steer the snake |
| **Space** | Pause and resume |
| **R** | Restart |
| **P** | Show or hide the agent's plan |

Each player has its own link, such as [`#astar`](https://cristianperezd.github.io/TFG-Snake/#astar), and [`#compare`](https://cristianperezd.github.io/TFG-Snake/#compare) opens the comparison.

To work on it (Node.js 22 or later):

```bash
cd web
npm install
npm run dev      # local server
npm test         # also checks the agents against the Python ones
npm run build    # web/dist
```

The tests replay the games in `tests/golden/`, recorded from the Python code, and check that the web agents make exactly the same moves, and that the PPO network gives the same probabilities as Stable Baselines 3. After changing the pretrained model, run `python web/scripts/export_ppo.py`. [`pages.yml`](../.github/workflows/pages.yml) runs the tests and publishes the page on every push to `main`.

## Benchmark

```bash
python benchmarks/search.py --save before.json      # time every search of three A* games
python benchmarks/search.py --compare before.json   # after a change: speed-up, and whether the decisions are the same
```

Both agents search from the same 239 positions, with the snake growing up to the end of each game. Replacing the copies of the snake and the board in each search node (up to `v1.7.2`) with a tuple of cells and an integer gave exactly the same paths and expanded nodes, much faster:

| Agent | Total before | Total after | Speed-up | Slowest search before | after |
|---|---:|---:|---:|---:|---:|
| A\* | 6,040 ms | 44.9 ms | 135× | 668 ms | 2.1 ms |
| GBFS | 155,380 ms | 196 ms | 793× | 17,012 ms | 10.3 ms |

Measured on one computer with Python 3.13; the times depend on the machine.

## Project structure

```
├── snake_ai/
│   ├── cli.py              # snake-ai command: play, train, evaluate
│   ├── agents.py           # Who can play: human, GBFS, A*, Safe A*
│   ├── recording.py        # GIF recording (--record)
│   ├── __main__.py         # python -m snake_ai
│   ├── game/
│   │   ├── game.py         # Game loop and board matrix
│   │   ├── snake.py, food.py
│   │   ├── render.py       # Drawing: board, snake, apple, side panel, overlays
│   │   ├── controls.py     # Window keys: pause, quit
│   │   ├── constants.py    # Board geometry and defaults (FPS, node limit)
│   │   └── colors.py       # Colour palette
│   ├── search/
│   │   ├── node.py         # Search node (heuristic + path cost)
│   │   ├── search_agent.py # Logic shared by the search agents
│   │   ├── gbfs.py         # GBFS and GBFSNode
│   │   ├── astar.py        # A* and AStarNode
│   │   └── safe_astar.py   # Safe A*: does not trap itself
│   └── rl/
│       ├── snake_env.py    # Gymnasium environment (SnakeAI-v0)
│       ├── train.py        # PPO training
│       ├── evaluate.py     # PPO evaluation
│       └── pretrained/     # The pretrained PPO agent (ppo_snake.zip)
├── web/
│   ├── src/                # Web version: game, agents, drawing and page (TypeScript)
│   ├── test/               # Its tests, against the games in tests/golden/
│   └── scripts/            # Exports the PPO network for the web
├── benchmarks/search.py    # Times the search agents
├── tests/                  # Regression and unit tests
├── docs/                   # Documentation and its images
└── pyproject.toml          # Package metadata, dependencies, pytest and Ruff settings
```
