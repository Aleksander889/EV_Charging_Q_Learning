import random
from dataclasses import dataclass

from config import CONFIG, Config


@dataclass(frozen=True, order=True)
class State:
    hours_left: int
    battery_percent: float
    price_level: int


class EVChargingEnvironment:
    def __init__(self, config: Config = CONFIG) -> None:
        self.config = config
        self.rng = random.Random(self.config.seed)
        self.reset()

    def reset(self) -> None:
        self.state = State(
            hours_left=self.config.episode_hours,
            battery_percent=self._random_start_battery_percent(),
            price_level=self._random_price_level(),
        )

    def _random_start_battery_percent(self) -> float:
        return float(
            self.rng.randrange(
                self.config.min_start_battery_percent,
                self.config.max_start_battery_percent + 1,
                self.config.battery_percent_step,
            )
        )

    def _random_price_level(self) -> int:
        return self.rng.randrange(len(self.config.electricity_prices))

    def _calculate_charged_kwh(self, action: int) -> float:
        """calculates the actual amount charged, capped by the remaining battery capacity"""
        charge_power_kw = self.config.charge_powers_kw[action]
        available_kwh = (
            (100 - self.state.battery_percent) / 100
        ) * self.config.battery_capacity_kwh
        return min(charge_power_kw, available_kwh)

    def _calculate_next_state(self, charged_kwh: float) -> State:
        new_battery_percent = (
            self.state.battery_percent
            + (charged_kwh / self.config.battery_capacity_kwh) * 100
        )
        return State(
            hours_left=self.state.hours_left - 1,
            battery_percent=new_battery_percent,
            price_level=self._random_price_level(),
        )

    def _calculate_terminal_reward(self, final_battery_percent: float) -> float:
        missing_percent = max(
            0.0, self.config.target_battery_percent - final_battery_percent
        )
        missing_kwh = (missing_percent / 100) * self.config.battery_capacity_kwh
        penalty = missing_kwh * self.config.shortfall_penalty
        bonus = (
            100.0
            if final_battery_percent >= self.config.target_battery_percent
            else 0.0
        )
        return bonus - penalty

    def _calculate_reward(
        self, charged_kwh: float, new_state: State, done: bool
    ) -> float:
        charging_cost = (
            charged_kwh * self.config.electricity_prices[self.state.price_level]
        )
        reward = -charging_cost

        if done:
            reward += self._calculate_terminal_reward(new_state.battery_percent)

        return reward

    def step(self, action: int) -> tuple[State, float, bool]:
        if not 0 <= action < self.config.num_actions:
            raise ValueError(f"Invalid action: {action}")

        if self.state.hours_left <= 0:
            raise RuntimeError("Episode finished. Call reset().")

        charged_kwh = self._calculate_charged_kwh(action)
        new_state = self._calculate_next_state(charged_kwh)
        done = new_state.hours_left == 0
        reward = self._calculate_reward(charged_kwh, new_state, done)

        self.state = new_state
        return self.state, reward, done
