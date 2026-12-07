from dataclasses import replace

import pytest

from ev_charging.agent import QLearningAgent
from ev_charging.environment import State


@pytest.fixture
def agent() -> QLearningAgent:
    return QLearningAgent()


@pytest.mark.parametrize(
    argnames=(
        "epsilon_start",
        "epsilon_min",
        "epsilon_decay_value",
        "expected_value",
    ),
    argvalues=[
        (1.0, 0.00001, 0.2, 0.0000128),
        (1.0, 0.01, 0.2, 0.01),
        (0.01, 0.01, 0.2, 0.01),
    ],
    ids=(
        "epsilon_decay",
        "limited_by_epsilon_min",
        "already_at_epsilon_min",
    ),
)
def test_epsilon_decay(
    agent: QLearningAgent,
    epsilon_start: float,
    epsilon_min: float,
    epsilon_decay_value: float,
    expected_value: float,
) -> None:
    agent.config = replace(
        agent.config,
        epsilon_start=epsilon_start,
        epsilon_min=epsilon_min,
        epsilon_decay=epsilon_decay_value,
    )

    agent.epsilon = epsilon_start

    for _ in range(7):
        agent.decay_epsilon()

    assert agent.epsilon == pytest.approx(expected=expected_value)


def test_get_q_values(agent: QLearningAgent) -> None:
    state = State(hours_left=12, battery_percent=50.0, price_level=2)

    initial_q_values = agent.get_q_values(state=state)

    assert initial_q_values == [0.0, 0.0, 0.0]
    assert agent.q_table[state] == [0.0, 0.0, 0.0]

    agent.q_table[state] = [1.0, -2.0, 3.0]

    stored_q_values = agent.get_q_values(state=state)

    assert stored_q_values == [1.0, -2.0, 3.0]


@pytest.mark.parametrize(
    argnames=("done", "expected_value"),
    argvalues=[(False, -2.75), (True, -2.50)],
    ids=("when_not_done", "when_done"),
)
def test_calculate_q_value(
    agent: QLearningAgent,
    done: bool,
    expected_value: float,
) -> None:
    agent.alpha = agent.gamma = 0.5
    current_state = State(hours_left=12, battery_percent=65.0, price_level=2)
    agent.q_table[current_state] = [-1.0, -2.0, 0.0]

    next_state = State(hours_left=11, battery_percent=65.0, price_level=0)
    agent.q_table[next_state] = [-2.0, -4.0, -1.0]

    action = 1
    reward = -3.0

    agent.calculate_q_value(
        current_state=current_state,
        next_state=next_state,
        action=action,
        done=done,
        reward=reward,
    )

    assert agent.q_table[current_state] == pytest.approx(
        expected=[-1.0, expected_value, 0.0]
    )


def test_choose_action(agent: QLearningAgent, monkeypatch: pytest.MonkeyPatch) -> None:
    def less_than_epsilon() -> float:
        return 0.2

    def more_than_epsilon() -> float:
        return 0.6

    def fixed_random_action(stop: int) -> int:
        assert stop == 3
        return 0

    current_state = State(hours_left=2, battery_percent=75.0, price_level=0)
    agent.q_table[current_state] = [-4.0, -5.0, -1.0]
    agent.epsilon = 0.5

    monkeypatch.setattr(agent.rng, "random", less_than_epsilon)
    monkeypatch.setattr(agent.rng, "randrange", fixed_random_action)

    assert agent.choose_action(state=current_state) == 0

    monkeypatch.setattr(agent.rng, "random", more_than_epsilon)
    assert agent.choose_action(state=current_state) == 2
