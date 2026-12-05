from dataclasses import replace
from ev_charging.agent import QLearningAgent
from ev_charging.environment import State, EVChargingEnvironment
from config import CONFIG, Config
from unittest import TestCase
from unittest.mock import patch
from typing import Any


class TestAgent(TestCase):
    def setUp(self) -> None:
        self.config: Config = CONFIG

    def _change_config(self, **changes: Any) -> None:
        self.config = replace(CONFIG, **changes)

    def _calculate_expected_q_value(
        self,
        reward: float,
        old_value: float,
        max_next_q: float = 0,
    ) -> float:
        target = reward + self.config.gamma * max_next_q
        return old_value + self.config.alpha * (target - old_value)

    def _generate_state(
        self,
        battery_percent: float = 25.0,
        hours_left: int = 8,
        price_level: int = 1,
    ) -> State:
        return State(
            battery_percent=battery_percent,
            hours_left=hours_left,
            price_level=price_level,
        )

    def test_update_continues_episode(
        self,
    ) -> None:
        """Verify update() updates the q_value in a predefined q_table."""

        agent = QLearningAgent(config=self.config, seed=self.config.seed)

        current_state = State(
            battery_percent=20.0,
            hours_left=12,
            price_level=0,
        )

        next_state = State(
            battery_percent=25.0,
            hours_left=11,
            price_level=1,
        )

        agent.q_table[current_state] = [-1.0, -2.0, -3.0]
        agent.q_table[next_state] = [-3.0, -2.0, -1.0]

        action: int = 2

        agent.update(
            current_state=current_state,
            action=action,
            next_state=next_state,
            done=False,
        )

        expected_q_value = self._calculate_expected_q_value(
            reward=-(0.60 * 6),
            old_value=-3.0,
            max_next_q=-1.0,
        )

        q_values = agent.q_table[current_state]
        self.assertAlmostEqual(q_values[0], -1.0)
        self.assertAlmostEqual(q_values[1], -2.0)
        self.assertAlmostEqual(q_values[action], expected_q_value)

    def test_update_terminal_episode(self) -> None:
        """Verify Q-value updates correctly on a
        terminal step without future rewards."""

        agent = QLearningAgent(config=self.config, seed=self.config.seed)

        action: int = 1
        price_level: int = 1

        current_state = State(
            battery_percent=75,
            hours_left=1,
            price_level=price_level,
        )

        next_state = State(
            battery_percent=80,
            hours_left=0,
            price_level=price_level,
        )

        q_values_current_state = [-1.0, -2.0, -3.0]
        q_values_next_state = [-3.0, -2.0, -1.0]

        agent.q_table[current_state] = q_values_current_state
        agent.q_table[next_state] = q_values_next_state

        reward = -(1.40 * 3)
        old_value = -2.0
        target = reward + 0.95 * (0.0)

        updated_q_value = -2.0 + 0.2 * (target - old_value)

        agent.update(
            current_state=current_state,
            action=action,
            next_state=next_state,
            done=True,
        )

        q_table_current_state: list[float] = agent.get_q_values(current_state)

        self.assertAlmostEqual(q_table_current_state[0], -1.0)
        self.assertAlmostEqual(q_table_current_state[1], updated_q_value)
        self.assertAlmostEqual(q_table_current_state[2], -3.0)

    def test_update_existing_q_value(self) -> None:
        agent = QLearningAgent(config=self.config, seed=self.config.seed)
        current_state: State = self._generate_state()
        next_state: State = self._generate_state(30.0, 7, 2)
        agent.q_table[current_state] = [-4.0, -3.0, -0.1]
        agent.q_table[next_state] = [-5.0, -2.0, -1.0]
        action: int = 2

        new_q_value = agent.calculate_new_q_value(
            current_state=current_state,
            next_state=next_state,
            action=action,
            done=False,
        )
        agent.update(
            current_state=current_state,
            action=action,
            next_state=next_state,
            done=False,
        )

        q_values = agent.q_table[current_state]
        self.assertAlmostEqual(q_values[0], -4.0)
        self.assertAlmostEqual(q_values[1], -3.0)
        self.assertAlmostEqual(q_values[action], new_q_value)

    def test_explorative_action(self) -> None:
        """Verify that the agent selects a random action when
        exploitation is disabled.

        Since the chosen action is unpredictable, patch.object()
        is used to mock rng.randrange() with a predefined return
        value of 1. The test also verifies that the exploration
        branch of choose_action() is executed.
        """

        self.config = replace(self.config, epsilon=1.0)
        agent = QLearningAgent(config=self.config, seed=self.config.seed)

        current_state = State(
            battery_percent=50,
            hours_left=3,
            price_level=1,
        )

        with patch.object(
            agent.rng,
            "randrange",
            return_value=1,
        ) as mock_randrange:
            chosen_action = agent.choose_action(current_state)
            self.assertEqual(chosen_action, 1)
            mock_randrange.assert_called_once_with(agent.num_actions)

    def test_exploitive_action(self) -> None:
        """Verify that the agent selects the greedy
        action when exploration is disabled."""
        self.config = replace(self.config, epsilon=0.0)
        agent = QLearningAgent(config=self.config, seed=self.config.seed)

        current_state = State(
            battery_percent=70,
            hours_left=5,
            price_level=2,
        )

        agent.q_table[current_state] = [-4.6, -3.4, -0.5]

        predicted_chosen_action: int = 2
        actual_chosen_action: int = agent.choose_action(current_state)

        self.assertEqual(predicted_chosen_action, actual_chosen_action)

    def test_reward_at_zero_hours(self) -> None:
        current_state = State(
            battery_percent=70.0,
            hours_left=1,
            price_level=1,
        )
        ev = EVChargingEnvironment()
        next_state, calculated_reward, done = ev.step(current_state=current_state, action=0)
        self.assertEqual(next_state.hours_left, 0)
        self.assertAlmostEqual(calculated_reward, -60.0)
        self.assertTrue(done)
