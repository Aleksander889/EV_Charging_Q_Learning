import random
from dataclasses import dataclass

from config import Config


@dataclass(frozen=True)
class State:
    battery_percent: float
    hours_left: int
    price_level: int


class EVChargingEnvironment:
    def __init__(self, config: Config, seed: int) -> None:
        self.config = config
        self.rng = random.Random(seed)
        self.battery_percent: float
        self.hours_left: int
        self.price_level: int
        self.reset()

    def reset(self) -> State:
        self.battery_percent = self._random_start_battery_percent()
        self.hours_left = self.config.episode_hours
        self.price_level = self._random_price_level()
        return self._state()

    def _random_start_battery_percent(self) -> float:
        # randrange stops before the stop value, so +1 keeps the configured maximum.
        return float(
            self.rng.randrange(
                self.config.min_start_battery_percent,
                self.config.max_start_battery_percent + 1,
                self.config.battery_percent_step,
            )
        )

    def _random_price_level(self) -> int:
        return self.rng.randrange(len(self.config.electricity_prices))

    def _state(self) -> State:
        return State(
            battery_percent=self.battery_percent,
            hours_left=self.hours_left,
            price_level=self.price_level,
        )

    def step(self, action: int) -> tuple[State, float, bool]:
        if not 0 <= action < len(self.config.charge_powers_kw):
            raise ValueError(f"Invalid action: {action}")

        if self.hours_left <= 0:
            raise RuntimeError("Episode finished. Call reset().")

        charge_power_kw = self.config.charge_powers_kw[action]
        available_kwh = (
            (100 - self.battery_percent) / 100
        ) * self.config.battery_capacity_kwh
        charged_kwh = min(charge_power_kw, available_kwh)

        self.battery_percent += (charged_kwh / self.config.battery_capacity_kwh) * 100
        reward = -charged_kwh * self.config.electricity_prices[self.price_level]
        self.hours_left -= 1
        done = self.hours_left == 0

        if done:
            missing_percent = max(
                0, self.config.target_battery_percent - self.battery_percent
            )
            missing_kwh = (missing_percent / 100) * self.config.battery_capacity_kwh
            reward -= missing_kwh * self.config.shortfall_penalty
        else:
            self.price_level = self._random_price_level()

        return self._state(), reward, done
