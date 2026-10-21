import yaml

from environment.traffic_light import TrafficLightEnv
from agents.base import EpsilonGreedyAgent
from agents.tab_q_learning import TabularQLAgent
from agents.tab_double_q_learning import TabularDoubleQLAgent
from agents.dqn import DeepQNAgent
from agents.double_dqn import DoubleDQNAgent
from agents.fixed_time import FixedTimeAgent

# Maps `agent.name` in a config to the agent class. Register new agents here.
AGENTS = {
    "q_learning": TabularQLAgent,
    "double_q_learning": TabularDoubleQLAgent,
    "dqn": DeepQNAgent,
    "double_dqn": DoubleDQNAgent,
    "fixed_time": FixedTimeAgent,
}


def load_config(path):
    """Read a YAML config file.

    Returns:
        `dict`: with the sections `agent`, `environment`, `training`, `evaluation` and `output`
    """
    with open(path) as f:
        return yaml.safe_load(f)


def build_env(config, render_mode=None) -> TrafficLightEnv:
    """Create the environment from the `environment` section of `config`.
    Every key must be an argument of `TrafficLightEnv.__init__`, missing ones use its defaults.

    Args:
        config: the dict returned by `load_config`
        render_mode: "human", "rgb_array" or None. Not part of the config since training does not render.
    """
    return TrafficLightEnv(**config.get("environment", {}), render_mode=render_mode)


def build_agent(config, env) -> EpsilonGreedyAgent:
    """Create the agent named by `agent.name` in `config`, see `AGENTS`.
    Every other key in the `agent` section must be an argument of the agent's constructor, missing ones use its defaults.

    Raises:
        ValueError: if `agent.name` is missing or not in `AGENTS`
    """
    params = dict(config["agent"])
    name = params.pop("name", None)
    if name not in AGENTS:
        raise ValueError(f"agent.name must be one of {list(AGENTS)}, got {name}")
    return AGENTS[name](env, **params)
