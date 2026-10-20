"""Train and evaluate one agent from a config file, then save its results, model, plots and a gif.

Usage (from the repository root):
    python src/train.py configs/q_learning_stochastic.yaml
"""
import argparse
import shutil
from pathlib import Path

import numpy as np

from utils.config import load_config, build_env, build_agent
from utils.plotting import plot_reward_per_episode, plot_epsilon_per_episode
from utils.video import record_episode, save_gif


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("config", help="path to a YAML config file")
    args = parser.parse_args()

    config = load_config(args.config)
    output = config["output"]
    results_dir = Path(output["results_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)
    # Keep the config next to the results so the run can be reproduced
    shutil.copy(args.config, results_dir / "config.yaml")

    agent = build_agent(config, build_env(config))

    n_episodes = config["training"]["n_episodes"]
    print(f"Training {type(agent).__name__} for {n_episodes} episodes")
    agent.train(n_episodes)

    rewards = agent.evaluate(config["evaluation"]["n_episodes"])
    print(f"Evaluation reward: mean {np.mean(rewards):.2f}, std {np.std(rewards):.2f}")

    agent.save_results(results_dir / "results.json")
    agent.save_model(results_dir)

    plots_dir = Path(output.get("plots_dir", results_dir / "plots"))
    plot_reward_per_episode(agent.get_reward_per_episode(), path=plots_dir / "reward_per_episode.png")
    plot_epsilon_per_episode(
        agent.get_epsilon_per_episode(),
        agent.initial_epsilon,
        agent.min_epsilon,
        agent.epsilon_decay,
        path=plots_dir / "epsilon_per_episode.png",
    )

    videos_dir = Path(output.get("videos_dir", results_dir / "videos"))
    frames = record_episode(agent, build_env(config, render_mode="rgb_array"))
    gif_path = save_gif(frames, videos_dir / "evaluation.gif", **output.get("video", {}))

    print(f"Saved results to {results_dir} and the gif to {gif_path}")


if __name__ == "__main__":
    main()
