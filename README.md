# traffic-light-control

Reinforcement learning agents that control the traffic lights of a four-way intersection, compared with a fixed-time signal. The environment is a custom [Gymnasium](https://gymnasium.farama.org/) environment.

![All agents side by side](results/comparison/all_agents.gif)

## Results

Means over 10 greedy evaluation episodes with random arrivals. The best value in each column is in bold.

| Agent | Training episodes | Total reward ↑ | Average wait (steps) ↓ | Longest wait (steps) ↓ | Average queue (cars) ↓ |
|---|---|---|---|---|---|
| Fixed-time (baseline) | none | -3489 | 11.43 | 36.2 | 16.60 |
| Q-learning | 100,000 | -761 | 6.16 | 35.6 | 8.51 |
| Double Q-learning | 100,000 | -892 | 5.93 | **30.6** | 8.02 |
| DQN | 1,000 | -653 | 6.07 | 37.5 | 8.14 |
| Double DQN | 1,000 | **-552** | **5.89** | 34.4 | **7.95** |

- Every learned agent cuts the average wait by 46-49% and the average queue by 49-52% compared with the baseline.
- The longest wait changes much less: from 15% better (Double Q-learning) to 4% worse (DQN).
- The gaps between the learned agents are small compared with the spread between episodes. Each agent was also evaluated on different random traffic, so this is not a reliable ranking of them.

[results.ipynb](results.ipynb) has the full comparison: charts, change over the baseline, training curves and loss.

## Environment

One side (N, S, E or W) is served at a time. A light must go green → yellow → all-red before another side can turn green.

- **State:** the current light (9 values), the traffic level on each side (empty, light, moderate or heavy) and whether the current side has been green or yellow for longer than a time threshold. That gives 4,608 combinations.
- **Actions:** all-red, or green or yellow for one of the four sides (9 in total). An illegal change leaves the light as it is and is penalized.
- **Reward per step:** +5 per car that passes, -1 per car waiting on a red side and -10 for an illegal action. The reward for passing cars decays by 5% per step once a side has been served for more than 3 steps.
- **Arrivals:** Poisson with a rate of 0.3 cars per side per step, or a fixed rotation in deterministic mode. Each side holds at most 25 cars, and any beyond that are turned away.
- **Episode end:** after 500 cars have passed or 500 steps.

These are the values used in `configs/`, where all of them can be changed.

## Agents

| Config name | Description |
|---|---|
| `fixed_time` | Baseline that ignores traffic: 3 steps green, 1 yellow and 1 all-red for each side in turn |
| `q_learning` | Tabular Q-learning |
| `double_q_learning` | Tabular Double Q-learning |
| `dqn` | Deep Q-network with two hidden layers of 64 units, experience replay and a target network |
| `double_dqn` | DQN with Double DQN targets |

## Setup

Developed with Python 3.12.

```bash
git clone https://github.com/HP-002/traffic-light-control.git
cd traffic-light-control
python -m venv .venv
source .venv/bin/activate
pip install numpy pandas matplotlib pillow pyyaml gymnasium torch ipykernel jinja2
```

## Usage

Train and evaluate an agent from the repository root:

```bash
python src/train.py configs/double_dqn_stochastic.yaml
```

This writes the config, metrics (`results.json`), learned model, plots and a gif of one episode to the `results_dir` set in the config. It overwrites any earlier results there.

To compare the agents, run `results.ipynb`. It reads the saved results of all five and rebuilds the joint gif without retraining. The notebooks in `notebooks/` train and evaluate one agent each, so their numbers can differ from the table above.

## Project structure

```
configs/          one YAML file per experiment
notebooks/        one notebook per agent
results/          saved metrics, models, plots and gifs
results.ipynb     comparison of all agents
src/
  train.py        trains and evaluates one agent from a config
  agents/         the baseline, tabular and deep agents
  environment/    the intersection and its rendering
  network/        the Q-network
  utils/          config loading, replay buffer, plots and gifs
```

To add an agent, subclass `EpsilonGreedyAgent` (or `TabularAgent` / `DeepNetworkAgent`) and register it in `AGENTS` in `src/utils/config.py`.
