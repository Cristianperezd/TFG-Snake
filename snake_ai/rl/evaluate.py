"""Load a trained PPO checkpoint, play some episodes and print score statistics.

Without a MODEL argument the pretrained agent shipped with the package is used.

Examples:
    snake-ai evaluate                                     # the pretrained agent
    snake-ai evaluate models/PPO-1686657037/990000.zip
    snake-ai evaluate models/PPO-1686657037/990000.zip --episodes 50 --no-render --seed 0
    snake-ai evaluate --episodes 1 --no-render --record ppo.gif   # needs the record extra
"""

import argparse
import os
import statistics

from snake_ai import recording
from snake_ai.game import controls
from snake_ai.game.constants import DIRECTIONS
from snake_ai.game.snake import is_out_of_bounds, next_position
from snake_ai.rl import PRETRAINED_MODEL, import_ppo
from snake_ai.rl.snake_env import SnakeEnv


def add_arguments(parser):
    parser.add_argument(
        "model",
        nargs="?",
        default=str(PRETRAINED_MODEL),
        help="checkpoint saved by snake-ai train (.zip); default: the pretrained agent",
    )
    parser.add_argument(
        "--episodes", type=int, default=50, help="number of episodes to play (default: %(default)s)"
    )
    parser.add_argument(
        "--render",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="show the game in a window (default: on)",
    )
    parser.add_argument(
        "--seed", type=int, default=None, help="random seed for the policy and the food positions"
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="episode step limit (default: 5000 with --masked-greedy, unlimited otherwise)",
    )
    parser.add_argument(
        "--game-over-delay",
        type=float,
        default=1.5,
        metavar="SECONDS",
        help="how long the game-over message stays in the window (default: %(default)s)",
    )
    parser.add_argument(
        "--masked-greedy",
        action="store_true",
        help="choose the most likely legal move instead of sampling",
    )
    recording.add_arguments(parser)


def check_arguments(parser, args):
    if args.masked_greedy and args.max_steps is None:
        args.max_steps = 5000
    if args.episodes < 1:
        parser.error("--episodes must be at least 1")
    if args.max_steps is not None and args.max_steps < 1:
        parser.error("--max-steps must be at least 1")
    if not args.game_over_delay >= 0:
        parser.error("--game-over-delay must be 0 or more")
    recording.check_arguments(parser, args)


def run(args):
    if not os.path.isfile(args.model):
        raise SystemExit(f"Model file not found: {args.model}")
    PPO = import_ppo()
    from stable_baselines3.common.utils import set_random_seed

    if args.seed is not None:
        set_random_seed(args.seed)  # Python's random (food), NumPy and PyTorch

    # Without a window, recording draws the frames off-screen
    render_mode = "human" if args.render else ("rgb_array" if args.record else None)
    env = SnakeEnv(render_mode=render_mode, max_episode_steps=args.max_steps)
    model = PPO.load(args.model, device="cpu")
    recorder = recording.from_arguments(args, fps=env.metadata["render_fps"])
    try:
        return play_episodes(args, env, model, recorder)
    finally:
        env.close()
        recording.save(recorder)


def capture(env, recorder):
    if recorder is not None:
        recorder.add_frame(env.display if env.render_mode == "human" else env.frame())


def legal_actions(snake):
    """The tail leaves on this move. The thesis observation counts it as blocked."""
    return [
        i
        for i, direction in enumerate(DIRECTIONS)
        if not is_out_of_bounds(pos := next_position(snake.head, direction))
        and pos not in snake.body[1:-1]
    ]


def masked_greedy(policy, obs, snake):
    actions = legal_actions(snake)
    if not actions:
        # Keep going straight so the game records the unavoidable collision.
        return DIRECTIONS.index(snake.direction)

    import torch

    with torch.no_grad():
        tensor, _ = policy.obs_to_tensor(obs)
        logits = policy.get_distribution(tensor).distribution.logits[0]
        return actions[logits[actions].argmax().item()]


def play_episodes(args, env, model, recorder):
    scores = []
    for episode in range(args.episodes):
        env.hud = {
            "episode": episode + 1,
            "episodes": args.episodes,
            "best": max(scores) if scores else None,
            "mean": statistics.mean(scores) if scores else None,
            "fps": recorder is None,
        }
        # Seeding the first reset is enough: later resets continue the same sequence
        obs, _ = env.reset(seed=args.seed if episode == 0 else None)
        capture(env, recorder)
        terminated = truncated = False
        while not (terminated or truncated or env.quit_requested):
            if args.masked_greedy:
                action = masked_greedy(model.policy, obs, env.snake)
            else:
                action, _ = model.predict(obs)
            obs, _, terminated, truncated, _ = env.step(action)
            capture(env, recorder)
        if env.quit_requested:
            print("Window closed, stopping.")
            break
        scores.append(env.score)
        suffix = " (step limit)" if truncated else ""
        if args.masked_greedy and terminated and not env.snake.fills_board():
            suffix = " (trapped)"
        print(f"Episode {episode + 1}: score {env.score}" + suffix)
        if truncated:
            reason = "step limit"
        else:
            reason = "board full" if env.snake.fills_board() else "collision"
        if recorder is not None:
            frame = env.frame(overlay=controls.game_over_text(reason))
            recorder.add_frame(frame, hold_ms=recording.GAME_OVER_MS)
        if not env.show_game_over(reason, args.game_over_delay):
            print("Window closed, stopping.")
            break

    if not scores:
        return scores
    print(
        f"Episodes: {len(scores)}  Mean: {statistics.mean(scores):.2f}  "
        f"Min: {min(scores)}  Max: {max(scores)}"
    )
    return scores
