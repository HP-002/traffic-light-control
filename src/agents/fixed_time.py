import json
from pathlib import Path

import numpy as np

from agents.base import EpsilonGreedyAgent
from environment.traffic_light import TrafficLightEnv
from environment.actions import Actions

class FixedTimeAgent(EpsilonGreedyAgent):
    """Baseline that ignores the traffic and cycles through the sides on a fixed timer, like a pre-timed signal.

    Each side (N, S, E, W in turn) gets `green_duration` steps of GREEN, one step of YELLOW and then
    `red_duration` steps of ALL_RED before the next side turns green. Every change in the cycle is legal.
    Nothing is learned, so `train` and `evaluate` both just run the cycle and log the rewards and metrics.
    """

    # GREEN and YELLOW action of each side, in the order the sides are served
    SIDES = (
        (Actions.N_GREEN, Actions.N_YELLOW),
        (Actions.S_GREEN, Actions.S_YELLOW),
        (Actions.E_GREEN, Actions.E_YELLOW),
        (Actions.W_GREEN, Actions.W_YELLOW),
    )

    def __init__(
        self,
        env: TrafficLightEnv,
        green_duration=3,
        red_duration=1,
        seed=42,
    ):
        """
        Args:
            env: the environment
            green_duration: steps each side stays GREEN
            red_duration: steps of ALL_RED between a side's YELLOW and the next side's GREEN.
                At least 1 since YELLOW can only change to ALL_RED.
            seed: seed for the random number generator (unused by the cycle, kept for `get_hyperparameters`)

        Raises:
            ValueError: if green_duration or red_duration is below 1
        """
        if green_duration < 1 or red_duration < 1:
            raise ValueError(
                f"green_duration and red_duration must be at least 1, got green_duration={green_duration}, "
                f"red_duration={red_duration}"
            )

        # Epsilon is 0 so `choose_action` always follows the cycle
        super().__init__(env, initial_epsilon=0.0, epsilon_decay=1.0, minimum_epsilon=0.0, seed=seed)

        self.green_duration = green_duration
        self.red_duration = red_duration

        # Action for each step of one full cycle. YELLOW lasts one step since staying YELLOW is illegal.
        self.cycle = [
            action
            for green, yellow in self.SIDES
            for action in [green] * green_duration + [yellow] + [Actions.ALL_RED] * red_duration
        ]

        # Steps taken in the current episode
        self.time = 0

    def start_episode(self):
        """Restart the cycle from the first side's GREEN."""
        self.time = 0

    def process_state(self, state):
        """The step of the episode the observation `state` belongs to. The observation itself is ignored.
        Called once per observation, so each call advances the timer by one step.
        """
        t = self.time
        self.time += 1
        return t

    def get_action_values(self, s):
        """Returns 1 for the action of the cycle at step `s` and 0 for the others."""
        values = np.zeros(self.n_actions)
        values[self.cycle[s % len(self.cycle)].value] = 1.0
        return values

    def _learn(self, s, action, reward, next_s, terminated):
        """Nothing to learn."""

    def get_hyperparameters(self):
        """Returns the durations of the cycle along with the seed."""
        return {
            "green_duration": self.green_duration,
            "red_duration": self.red_duration,
            "seed": self.seed,
        }

    def save_model(self, directory):
        """Save the cycle (action names, one per step) to `directory/cycle.json`."""
        with open(Path(directory) / "cycle.json", "w") as f:
            json.dump([action.name for action in self.cycle], f, indent=2)
