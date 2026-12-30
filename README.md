# Snake: Intelligent Agents

[![Tests](https://github.com/Cristianperezd/TFG-Snake/actions/workflows/tests.yml/badge.svg)](https://github.com/Cristianperezd/TFG-Snake/actions/workflows/tests.yml)
[![Python 3.10 – 3.13](https://img.shields.io/badge/python-3.10%20%E2%80%93%203.13-blue)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE.txt)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![Play in the browser](https://img.shields.io/badge/%E2%96%B6%20play-in%20the%20browser-brightgreen)](https://cristianperezd.github.io/TFG-Snake/)

A Snake game and the agents that play it: search algorithms and a neural network trained with reinforcement learning. It started as my Bachelor's Thesis in Computer Engineering (Universitat Autònoma de Barcelona, 2023), and version 2 improves on it: the new A\* eats almost 8 times as many apples as the original.

### [▶ Play in the browser](https://cristianperezd.github.io/TFG-Snake/)

Play it yourself, watch an agent with its plan drawn on the board, or [compare the four](https://cristianperezd.github.io/TFG-Snake/#compare) side by side.

<p align="center">
  <a href="https://cristianperezd.github.io/TFG-Snake/"><img src="docs/web.png" alt="The web version: Safe A* playing, with its path to the apple drawn on the board" width="760"></a>
</p>

## Results

The score is the number of apples eaten. The most possible is 622, which fills the 25×25 board.

| Agent | Mean score | Min – Max | In the thesis |
|---|---:|---:|---:|
| **Safe A\*** (new) | **617.52** | 602 – 622 | |
| A\* | 78.92 | 38 – 120 | 78.34 |
| GBFS | 45.12 | 26 – 69 | 42.94 |
| PPO | 34.10 | 1 – 70 | 20.90 |

The search agents play 50 games with `snake-ai play --agent AGENT --games 50 --headless --seed 1`, and PPO plays [150 episodes](docs/usage.md). The [thesis results](docs/thesis-results.md) come from 50 unseeded games per agent.

<p align="center">
  <img src="docs/safe-astar-demo.gif" alt="A whole game of Safe A*, sped up: the snake almost fills the board" width="340">
</p>

## The agents

- **GBFS** (Greedy Best-First Search) always explores the position closest to the apple.
- **A\*** also counts the moves made so far. Neither of the two checks what happens after eating, so in the end they trap themselves.
- **Safe A\*** only eats if the snake can still reach its tail afterwards, and until then it follows its tail. Only after three laps without eating does it take the risk. It also knows when the body will have left each cell, and keeps the free cells together. It filled the board in 5 of the 50 games; the rest stop a few apples before, with hardly any room left to move.
- **PPO** learned by playing about 5 million moves. It only sees where the apple is and whether each neighbouring cell is free, so it cannot plan around its own body.

[How it works](docs/how-it-works.md) explains them in detail, with the architecture of the code.

## Run it

Requires Python 3.10 or later.

```bash
git clone https://github.com/Cristianperezd/TFG-Snake.git
cd TFG-Snake
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/macOS: source .venv/bin/activate
pip install -e .            # the game and the search agents
pip install -e ".[rl]"      # also PPO (Stable Baselines 3 and PyTorch)
pip install -e ".[record]"  # also saving games as GIFs
```

```bash
snake-ai play --agent safe-astar --show-path   # watch an agent and its plan
snake-ai play --agent human                    # play with the arrow keys
snake-ai evaluate                              # watch the pretrained PPO agent
snake-ai train                                 # train your own
```

## Documentation

- [Using the command line](docs/usage.md): every option, and training and evaluating PPO.
- [How it works](docs/how-it-works.md): the agents, the environment and the architecture.
- [Full-board PPO](docs/board-ppo.md): training and comparing the 10x10 agent with Safe A*.
- [Development](docs/development.md): tests, web version, benchmark and project structure.
- [Results of the thesis](docs/thesis-results.md) and the [full text](https://ddd.uab.cat/record/280737) (in Catalan).
- [Changelog](CHANGELOG.md). The code as submitted in 2023 is at [`v1.0.0`](../../tree/v1.0.0).

## License

[MIT](LICENSE.txt)
