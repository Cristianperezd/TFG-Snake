# Changelog

Versions follow [Semantic Versioning](https://semver.org/):

- **1.x** is the thesis project, cleaned up and made reproducible. Agent behaviour and results match the thesis.
- **2.x** contains improvements beyond the thesis.

## [2.0.0] - 2026-12-25

The first version that goes beyond the thesis: an A\* that scores 617.5 apples on average instead of 78.9, and a new web version. The thesis agents play exactly the same games as in 1.8.0.

### Added
- `snake-ai play --agent safe-astar`: an improved A\*. It measures cost and heuristic in the same unit, knows when the body will have left each cell, and only eats if the snake can still reach its tail afterwards. The thesis agents do not change.
- A new web version, in `web/`, written in TypeScript. It opens at once instead of downloading a Python runtime, works on phones, follows the system's light or dark theme and has all the agents, PPO included. "Compare agents" shows the four at the same time. Its tests check that the agents play exactly as the Python ones.

### Removed
- The pygbag version of the page, `snake_ai.browser` and `web/build.py`, replaced by the new web version.

### Changed
- Agents can return a path that stops before the food: the game asks for another one when it ends.
- `Game.board` is built when it is read, instead of on every frame, and `Game.update_board` is gone. This makes long games faster.

### Fixed
- The apple keeps its colour in GIFs of long games (`--record`). It could come out grey.
- The game no longer hangs when the snake fills the board. It looked forever for a free cell for the next apple; now the game ends with the reason `board full` and a "You win!" message. In `SnakeEnv` the episode terminates, keeping the reward of the last apple. The thesis agents never get that far, so their games do not change.

## [1.8.0] - 2026-12-22

Much faster search agents. The games, agents' decisions and scores are the same as in 1.7.2.

### Added
- `benchmarks/search.py` times the searches of A\* and GBFS, and checks with a fingerprint of the paths and expanded nodes whether two versions take the same decisions.
- Regression tests with two whole GBFS games and 12 single searches of each agent (result and expanded nodes), recorded at 1.7.2.

### Changed
- A\* searches are about 135 times faster and GBFS searches about 790 times (three games, 239 searches). Each search node keeps the snake as a tuple of cells and an integer with one bit per cell, instead of deep copies of the snake and food and a new board matrix; visited boards are in a set instead of a list, and A\* uses a heap instead of sorting its queue. The 50-game evaluation of A\* takes about 3 s instead of 86 s.
- `SearchAgent.simulate_move` and `is_valid_direction` are replaced by `Node.children()`, which also replaces `GBFS.expand` and the `parent` argument of `Node`. Nodes no longer have `board` and `snake`, and their `food` is a cell number.

## [1.7.2] - 2026-11-28

### Fixed
- The browser version opened with the game stretched into a square until the browser window was resized. pygbag fits the canvas to the page once, at start-up, when the canvas is still 1×1 because the game has not opened its 700×500 window yet. The page now fits the canvas again whenever the game changes its size.

## [1.7.1] - 2026-11-28

### Changed
- The browser version has a loading screen in the game's colours: a small animated snake, the download status and a dark page, instead of pygbag's default green "Loading, please wait..." box on a light-blue page. It comes from `web/template.tmpl`, pygbag 0.9.3's default page with only the colours and the loading screen changed. The focus outline around the game is gone too.

## [1.7.0] - 2026-11-28

Playable in the browser. The games, agents' decisions and scores are the same as in 1.6.0 (the regression tests pass unchanged, and headless runs print exactly the same output).

### Added
- A browser version at https://cristianperezd.github.io/TFG-Snake/, built with pygbag (pygame compiled to WebAssembly) from the same `snake_ai` code. A menu chooses Human, A\* or GBFS (keys 1 / 2 / 3); P shows the search agent's path, + / - change the speed, Space pauses, R restarts and M or Esc go back to the menu. The agents play game after game, and the side panel keeps the best score and average. There is no PPO agent: it needs PyTorch, which does not run in the browser.
- `snake_ai.browser.App`, the browser's menu and game loop, as a state machine that never blocks, with tests that run without a browser.
- `web/main.py` (the pygbag entry point) and `web/build.py`, which builds the page, leaving out `snake_ai.rl` (`python web/build.py --serve` to try it locally).
- A GitHub Actions workflow (`pages.yml`) that builds the page and deploys it to GitHub Pages on pushes to `main`, and only builds it on pull requests.
- README: a "Play in the browser" link and a section on the browser version.

### Changed
- `Game.step` is split into `Game.steer` (arrow keys) and `Game.advance` (one frame, without reading events or waiting), so the browser loop can play the same games. `step` still does exactly the same.
- `AGENTS`, `AGENT_NAMES` and `make_agent` moved from `snake_ai.cli` to the new `snake_ai.agents`, which does not import the RL code (the CLI still exports them).
- The side panel's key hints can be set per game (`Game.hints`).

## [1.6.0] - 2026-11-28

Better visualization. Only the drawing changes: games, agents' decisions, observations, rewards and scores are the same as in 1.5.0 (the regression tests pass unchanged, and headless runs print exactly the same output).

### Added
- A side panel next to the board with the agent, score, length, game number, best score, average so far and FPS. The window is now 700×500; the board is still 25×25 cells.
- `snake-ai play --show-path`: draws the path the search agent plans to the apple and, lightly, the cells its last search expanded. The agents expose them in `SearchAgent.expanded` and `SearchAgent.planned_path()`, recorded without changing their decisions.
- Space pauses and resumes, and Esc quits like closing the window, in `snake-ai play` and in the `SnakeEnv` human window (`snake-ai evaluate`).
- A game-over message with the reason (collision, no path, step limit) between games, for `--game-over-delay` seconds (default 1.5; skipped with `--headless` and `--fps 0`). Also in `snake-ai evaluate`.
- `--record PATH` in `snake-ai play` and `snake-ai evaluate` saves the run as an animated GIF, with `--record-every N` and `--record-scale F` for smaller files. It also works without a window (`--headless`, `--no-render`). Needs Pillow, from the new `record` extra.
- `SnakeEnv.frame(overlay=None)` returns the current frame as an array in any render mode, and `SnakeEnv.hud` adds the episode statistics to its side panel.
- `docs/ppo-demo.gif`, the pretrained PPO agent playing.

### Changed
- New look: a dark checkerboard board, a snake whose body fades from head to tail with eyes facing where it moves, and a round apple. The drawing code is in `snake_ai/game/render.py` and is shared by the game and `SnakeEnv`; `Snake.draw` and `Food.draw` were removed.
- `SnakeEnv` renders with the same look. The `"human"` window adds the side panel; `"rgb_array"` frames still show only the board (500×500×3), and the new `SnakeEnv.frame()` returns the full frame, panel included.
- `docs/astar-demo.gif` was recorded again with `--record`, with the new look and `--show-path`.
- CI installs the `record` extra to run the recording tests.
- README: the Mermaid architecture diagram was replaced by an SVG diagram, with light and dark variants that follow the GitHub theme.

### Fixed
- In human play, driving the snake off the bottom or right edge of the board raised an `IndexError` instead of ending the game: the board was updated before checking the collision. The bug dates back to the thesis code; the search agents never leave the board, so their results are unchanged.

## [1.5.0] - 2026-11-27

### Added
- A pretrained PPO agent, `snake_ai/rl/pretrained/ppo_snake.zip` (~150 KB), trained with the thesis configuration (`snake-ai train --seed 0`, 5,109,760 steps). `snake-ai evaluate` uses it when no `MODEL` is given, so `pip install -e ".[rl]"` followed by `snake-ai evaluate` is enough to watch it play. Over 150 seeded episodes it scores 34.10 on average (1 – 70); see the README for the comparison with the thesis.
- `SnakeEnv(render_mode=None, max_episode_steps=None)`: render mode validated against `metadata["render_modes"]` (`"human"`, `"rgb_array"`) and optional truncation after `max_episode_steps` steps.
- `reset(seed=..., options=...)`: a seed also seeds Python's `random` module, which places the food, so seeded episodes are reproducible.
- `"rgb_array"` render mode: `render()` returns the frame as a 500×500×3 `uint8` array, without opening a window.
- The environment is registered with Gymnasium as `SnakeAI-v0` when `snake_ai.rl` is imported.
- Tests for the Gymnasium API (`gymnasium.utils.env_checker.check_env`, seeding, truncation, render modes, `gymnasium.make`) and for the pretrained model.

### Changed
- `snake-ai evaluate`: `MODEL` is optional. `--max-steps` uses the environment's truncation instead of breaking out of the loop, and `--seed` seeds the first `reset()`.
- The `"human"` window is opened on the first `render()` call instead of in `reset()`, and `close()` only closes the window.
- README: how to try the pretrained agent, how to train your own, the environment's API and the measured results.

### Fixed
- `SnakeEnv` did not follow the Gymnasium API: `reset()` did not accept `options` nor call `super().reset()`, there was no `metadata` and `render()` needed a window opened by `reset()`. Callers had to set `env.render_mode` after creating the environment.
- `snake-ai evaluate` failed with a traceback when the model file did not exist.

### Known issues
- Training in 10,000-step chunks (one checkpoint each) makes PPO run whole 2,048-step rollouts, so each chunk runs 10,240 steps and the default run does 5,109,760 steps instead of 4,990,000. Kept as in the thesis and documented.

The dynamics, observations and rewards are unchanged: the regression tests pass, and 2,000 random-action episodes (619,521 steps) give identical observations, rewards and scores with the 1.4.0 and 1.5.0 environments.

## [1.4.0] - 2026-11-27

### Added
- `pyproject.toml`: the project installs as the `snake-ai` package with `pip install -e .`. Optional extras: `rl` (Stable Baselines 3, TensorBoard) and `test` (pytest). The version is defined once, in `snake_ai.__version__`.
- A single `snake-ai` command with subcommands: `snake-ai play`, `snake-ai train` and `snake-ai evaluate MODEL`, with the same options as the old scripts. `python -m snake_ai` works too, and `snake-ai --version` prints the version.
- A clear error message when `train` or `evaluate` run without Stable Baselines 3 installed.
- [Ruff](https://github.com/astral-sh/ruff) for linting and formatting, configured in `pyproject.toml` and checked in CI.
- Mermaid architecture diagram in the README.
- `.gitattributes` enforcing LF line endings.
- Python, license and Ruff badges in the README.
- Tests for the `snake-ai` entry point.

### Changed
- The modules moved from the repository root into the `snake_ai` package: `snake_ai.game` (`game`, `snake`, `food`, `constants`, `colors`), `snake_ai.search` (`node`, `search_agent`, `gbfs`, `astar`) and `snake_ai.rl` (`snake_env`, `train`, `evaluate`). `GBFSNode` and `AStarNode` now live in `gbfs.py` and `astar.py`.
- The code is formatted with Ruff (formatting only).
- CI installs the package with `pip install -e ".[test]"`.

### Removed
- `main.py`, `train_ppo.py` and `evaluate_ppo.py`: use `snake-ai play`, `snake-ai train` and `snake-ai evaluate`.
- `requirements.txt`, `requirements-test.txt` and `pytest.ini`, replaced by `pyproject.toml`.
- The `Documentation/` folder with the outdated PlantUML class diagram. The original is still available at [`v1.0.0`](https://github.com/Cristianperezd/TFG-Snake/tree/v1.0.0/Documentation).

Agent behaviour is unchanged: the regression tests pass, and `snake-ai play --games 50 --headless --seed 1` prints exactly the same scores as `python main.py --games 50 --headless --seed 1` in 1.3.0.

## [1.3.0] - 2026-11-27

### Added
- Command-line interface for `main.py`: `--agent {human,gbfs,astar}`, `--games`, `--fps`, `--seed`, `--headless` and `--max-steps`. It prints each game's score and why it ended, plus mean, min and max. `--games 50` reproduces the thesis evaluation.
- Command-line options for the PPO scripts: total timesteps, checkpoint frequency, run name, output folders and seed for training; checkpoint path, number of episodes, rendering on/off, seed and a step limit for evaluation.
- `tensorboard` in `requirements.txt` (the training script logs to TensorBoard).
- Tests for the command-line options and for how games end.

### Changed
- Renamed `checkenv.py` to `train_ppo.py` and `load_models.py` to `evaluate_ppo.py`. Their defaults match the previous hard-coded values (10,000-step checkpoints, ~5M steps, 50 evaluation episodes).
- `Game.step()` returns `True` when the game is over and stores the reason in `Game.end_reason`, instead of returning the score. `Game` takes `fps` and `render` arguments.
- The default frame rate (30 FPS) and the GBFS node limit (2,000) are defined in `constants.py`.

### Fixed
- The process exited as soon as the snake died or the window was closed, so only one game could be played per run.
- The game always wrapped the current state in an `AStarNode` when an agent replanned, also for GBFS. Each agent now uses its own node type. This does not change any search result: the root node is the only one in the queue when it is expanded, so its ordering is never used.
- A game where the agent found no path before eating anything looped forever, because a score of 0 meant "game still running".
- The PPO evaluation drew every frame twice.

The regression tests confirm that A\* games, GBFS searches and RL environment episodes are still identical to the thesis code.

## [1.2.0] - 2026-11-27

### Changed
- Removed the outdated `AStar.py`. The A\* used in the thesis experiments (`AStar_copy.py`, class `AStarCo`) is now `astar.py`, class `AStar`.
- Renamed modules to snake_case (`gbfs.py`, `snake_env.py`, …).
- Moved the logic shared by GBFS and A\* into a `SearchAgent` base class.
- Replaced the 560-colour palette module with the five colours in use.
- Removed dead code, debug prints and unused imports, and translated comments to English.

### Added
- Test suite (`pytest`) with regression tests against traces recorded from the thesis code, plus unit tests.
- GitHub Actions workflow running the tests on Python 3.10–3.13 for every push and pull request.

The regression tests confirm that A\* games, GBFS searches and RL environment episodes are identical before and after the cleanup.

## [1.1.0] - 2026-11-27

### Added
- README with thesis results, approach, usage and an A\* gameplay demo.
- `requirements.txt`.

### Fixed
- Food spawning crashed on Python 3.12+ (`random.randint()` with a float argument).

## [1.0.0] - 2023-07

Original submission of the Bachelor's Thesis (Universitat Autònoma de Barcelona).

[1.8.0]: https://github.com/Cristianperezd/TFG-Snake/compare/v1.7.2...v1.8.0
[1.7.2]: https://github.com/Cristianperezd/TFG-Snake/compare/v1.7.1...v1.7.2
[1.7.1]: https://github.com/Cristianperezd/TFG-Snake/compare/v1.7.0...v1.7.1
[1.7.0]: https://github.com/Cristianperezd/TFG-Snake/compare/v1.6.0...v1.7.0
[1.6.0]: https://github.com/Cristianperezd/TFG-Snake/compare/v1.5.0...v1.6.0
[1.5.0]: https://github.com/Cristianperezd/TFG-Snake/compare/v1.4.0...v1.5.0
[1.4.0]: https://github.com/Cristianperezd/TFG-Snake/compare/v1.3.0...v1.4.0
[1.3.0]: https://github.com/Cristianperezd/TFG-Snake/compare/v1.2.0...v1.3.0
[1.2.0]: https://github.com/Cristianperezd/TFG-Snake/compare/v1.1.0...v1.2.0
[1.1.0]: https://github.com/Cristianperezd/TFG-Snake/compare/v1.0.0...v1.1.0
[1.0.0]: https://github.com/Cristianperezd/TFG-Snake/tree/v1.0.0
