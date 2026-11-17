import random

from config import Config
from ev_charging.environment import State


class QLearningAgent:
    def __init__(self, config: Config, seed: int) -> None:
        self.config = config
        self.rng = random.Random(seed)

        self.num_actions = len(self.config.charge_powers_kw)
        self.alpha = self.config.alpha
        self.gamma = self.config.gamma
        self.q_table: dict[State, list[float]] = {}

    def get_q_values(self, state: State) -> list[float]:
        if state not in self.q_table:
            self.q_table[state] = [0.0 for _ in range(self.num_actions)]
        return self.q_table[state]

    def update(
        self, state: State, action: int, reward: float, next_state: State, done: bool
    ) -> None:
        q_values = self.get_q_values(state)
        old_value: float = q_values[action]

        if done:
            target = reward
        else:
            next_q_values = self.get_q_values(next_state)
            target = reward + self.gamma * max(next_q_values)

        q_values[action] = old_value + self.alpha * (target - old_value)
