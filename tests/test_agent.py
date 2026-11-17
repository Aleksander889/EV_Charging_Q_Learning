from dataclasses import replace
from ev_charging.agent import QLearningAgent, State
from config import CONFIG
from unittest import TestCase


class TestAgent(TestCase):
    def setUp(self) -> None:
        self.test_config = replace(CONFIG, alpha=0.5, gamma=0.9)
        self.agent = QLearningAgent(self.test_config, seed=0)

    def test_update_continues_episode(self) -> None:
        current_state = State(battery_percent=20.0, hours_left=12, price_level=0)
        next_state = State(battery_percent=25.0, hours_left=11, price_level=1)

        self.agent.update(
            state=current_state,
            action=1,
            reward=-2.0,
            next_state=next_state,
            done=False,
        )

        q_values = self.agent.get_q_values(current_state)

        self.assertAlmostEqual(q_values[1], -1.0)
        self.assertAlmostEqual(q_values[0], 0.0)
        self.assertAlmostEqual(q_values[2], 0.0)
