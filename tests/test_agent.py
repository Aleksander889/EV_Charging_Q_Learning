from dataclasses import replace
from ev_charging.agent import QLearningAgent
from config import CONFIG
from unittest import TestCase


class TestAgent(TestCase):
    def setUp(self) -> None:
        self.test_config = replace(CONFIG, alpha=0.5, gamma=0.9)
        self.agent = QLearningAgent(self.test_config, seed=0)

    def test_update_continues_episode(self) -> None:
        state = (20.0, 12, 0)
        next_state = (25.0, 11, 1)
