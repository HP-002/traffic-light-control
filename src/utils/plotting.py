from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

def _show_or_save(path=None):
    """Save the current figure to `path` if provided, else show it. The figure is closed either way."""
    if path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(path, dpi=150, bbox_inches="tight")
    else:
        plt.show()
    plt.close()


def plot_reward_per_episode(reward_per_episode: list, path=None):
    plt.plot(range(1, len(reward_per_episode) + 1), reward_per_episode)
    plt.xlabel("Episode")
    plt.ylabel("Total Reward per Episode")
    plt.title("Total Reward per Episode")
    _show_or_save(path)


def plot_epsilon_per_episode(epsilon_per_episode: list, initial_epsilon, minimum_epsilon, epsilon_decay, path=None):
    label = f"initial_epsilon={initial_epsilon}, minimum_epsilon={minimum_epsilon}, epsilon_decay={epsilon_decay}"
    plt.plot(range(1, len(epsilon_per_episode) + 1), epsilon_per_episode, label=label)
    plt.xlabel("Episode")
    plt.ylabel("Epsilon")
    plt.title("Epsilon per Episode")
    plt.legend()
    _show_or_save(path)
