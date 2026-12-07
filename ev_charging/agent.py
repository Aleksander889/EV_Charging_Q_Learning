import random

from config import CONFIG, Config
from ev_charging.environment import State


class QLearningAgent:
    def __init__(self, config: Config = CONFIG) -> None:
        self.config = config
        self.rng = random.Random(self.config.seed)
        self.alpha = self.config.alpha
        self.gamma = self.config.gamma
        self.epsilon = self.config.epsilon_start
        self.q_table: dict[State, list[float]] = {}

    def decay_epsilon(self) -> None:
        self.epsilon = max(
            self.config.epsilon_min,
            self.epsilon * self.config.epsilon_decay,
        )

    def get_q_values(self, state: State) -> list[float]:
        if state not in self.q_table:
            self.q_table[state] = [0.0 for _ in range(self.config.num_actions)]
        return self.q_table[state]

    def calculate_q_value(
        self,
        current_state: State,
        next_state: State,
        action: int,
        done: bool,
        reward: float,
    ) -> None:

        max_next_q = 0.0 if done else max(self.get_q_values(state=next_state))

        q_values = self.get_q_values(current_state)
        old_value: float = q_values[action]

        target = reward + self.gamma * max_next_q
        new_q_value = old_value + self.alpha * (target - old_value)

        self.q_table[current_state][action] = new_q_value

    def choose_action(self, state: State) -> int:
        exploration_choice = self.rng.random()

        if exploration_choice < self.epsilon:
            return self.rng.randrange(self.config.num_actions)
        else:
            q_values = self.get_q_values(state)
            return q_values.index(max(q_values))
