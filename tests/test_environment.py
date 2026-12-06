import pytest
from ev_charging.environment import EVChargingEnvironment
from dataclasses import replace
from ev_charging.environment import State


@pytest.fixture
def env() -> EVChargingEnvironment:
    return EVChargingEnvironment()


def test_reset(env: EVChargingEnvironment) -> None:
    env.state = replace(env.state, hours_left=1, battery_percent=95.0, price_level=1)
    old_state = env.state
    env.reset()
    new_state = env.state

    assert new_state.hours_left == 12
    assert new_state != old_state
    assert env.state == new_state


def test_random_battery_percent_generator(env: EVChargingEnvironment) -> None:
    env.config = replace(
        env.config,
        min_start_battery_percent=10,
        max_start_battery_percent=25,
        battery_percent_step=5,
    )
    valid_percentages = [10, 15, 20, 25]
    for _ in range(1000):
        battery_start_percent = env._random_start_battery_percent()  # pyright: ignore[reportPrivateUsage]
        assert battery_start_percent in valid_percentages


def test_random_price_level_generator(env: EVChargingEnvironment) -> None:
    valid_integers = [0, 1, 2]
    for _ in range(1000):
        price_integer = env._random_price_level()  # pyright: ignore[reportPrivateUsage]
        assert price_integer in valid_integers


@pytest.mark.parametrize(
    ("battery_percent", "action", "expected_kwh"),
    [
        (95.0, 2, 3.0),
        (50.0, 2, 6.0),
        (75.0, 0, 0.0),
    ],
    ids=["limited-by_capacity", "limited-by-power", "no-charging"],
)
def test_charged_kwh_calculation(
    env: EVChargingEnvironment,
    battery_percent: float,
    action: int,
    expected_kwh: float,
) -> None:
    env.reset()
    env.state = replace(env.state, battery_percent=battery_percent)

    charged_kwh = env._calculate_charged_kwh(action=action)  # pyright: ignore[reportPrivateUsage]

    assert charged_kwh == pytest.approx(expected=expected_kwh)


def test_next_state_calculation(env: EVChargingEnvironment) -> None:
    env.state = replace(env.state, battery_percent=50.0)
    charged_kwh = 30.0
    old_state = env.state
    next_state = env._calculate_next_state(charged_kwh=charged_kwh)  # pyright: ignore[reportPrivateUsage]

    assert next_state.battery_percent == pytest.approx(expected=100.0)
    assert next_state.hours_left == (old_state.hours_left - 1)


@pytest.mark.parametrize(
    argnames=("target_battery_percent", "final_battery_percent", "shortfall_penalty", "expected_reward"),
    argvalues=[
        (10, 10.0, 10.0, 100.0),
        (5, 4.0, 20.0, -12.0),
        (5, 5.5, 10.0, 100.0),
    ],
    ids=(
        "bonus_awarded_at_target_percent",
        "penalty_given_when_target_not_reached",
        "bonus_awarded_over_target_percent",
    ),
)
def test_terminal_reward_calculation(
    env: EVChargingEnvironment,
    target_battery_percent: int,
    final_battery_percent: float,
    shortfall_penalty: float,
    expected_reward: float,
) -> None:
    env.config = replace(
        env.config,
        target_battery_percent=target_battery_percent,
        shortfall_penalty=shortfall_penalty,
    )

    terminal_reward = env._calculate_terminal_reward(  # pyright: ignore[reportPrivateUsage]
        final_battery_percent=final_battery_percent
    )

    assert terminal_reward == pytest.approx(expected=expected_reward)


@pytest.mark.parametrize(
    argnames=(
        "charged_kwh",
        "new_state",
        "done",
        "state_price_level",
        "expected_reward",
    ),
    argvalues=[
        (
            6.0,
            State(hours_left=11, battery_percent=55.0, price_level=0),
            False,
            2,
            -16.8,
        ),
        (3.0, State(hours_left=11, battery_percent=65.0, price_level=2), False, 1, -4.2),
        (3.0, State(hours_left=11, battery_percent=50.0, price_level=1), False, 0, -1.8),
        (0.0, State(hours_left=11, battery_percent=50.0, price_level=0), False, 2, 0.0),
    ],
    ids=(
        "high_price",
        "medium_price",
        "low_price",
        "no_charging",
    ),
)
def test_reward_calculation_not_done(
    env: EVChargingEnvironment,
    charged_kwh: float,
    new_state: State,
    done: bool,
    expected_reward: float,
    state_price_level: int,
) -> None:
    env.state = replace(env.state, price_level=state_price_level)
    reward = env._calculate_reward(  # pyright: ignore[reportPrivateUsage]
        charged_kwh=charged_kwh,
        new_state=new_state,
        done=done,
    )

    assert reward == pytest.approx(expected=expected_reward)


@pytest.mark.parametrize("action", [-1, 3])
def test_invalid_action(
    env: EVChargingEnvironment,
    action: int,
) -> None:
    with pytest.raises(ValueError):
        env.step(action=action)


def test_zero_hours(env: EVChargingEnvironment) -> None:
    env.state = replace(env.state, hours_left=0)
    with pytest.raises(RuntimeError):
        env.step(action=1)


@pytest.mark.parametrize(
    argnames=("hours_left", "expected_done", "expected_reward"),
    argvalues=[
        (2, False, -16.8),
        (1, True, 83.2),
    ],
    ids=("intermediate_step", "terminal_step"),
)
def test_step(
    env: EVChargingEnvironment,
    hours_left: int,
    expected_done: bool,
    expected_reward: float,
) -> None:
    env.config = replace(
        env.config,
        target_battery_percent=60,
    )

    env.state = replace(
        env.state,
        hours_left=hours_left,
        battery_percent=50.0,
        price_level=2,
    )

    new_state, reward, done = env.step(action=2)

    assert new_state.battery_percent == pytest.approx(60.0)
    assert new_state.hours_left == hours_left - 1
    assert reward == pytest.approx(expected=expected_reward)
    assert done is expected_done
    assert env.state == new_state
