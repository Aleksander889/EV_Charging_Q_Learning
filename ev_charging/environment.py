import random

from config import Config

State = tuple[float, int, int]


class EVChargingEnvironment:
    def __init__(self, config: Config, seed: int) -> None:
        self.config = config
        self.rng = random.Random(seed)

        self.battery_soc: float | None = None
        self.hours_left: int | None = None
        self.price_level: int | None = None

    def reset(self) -> State:
        self.battery_soc = self.rng.randrange(
            self.config["min_start_soc"],
            self.config["max_start_soc"] + 1,  # Includes max_start_soc value of 70.
            self.config["soc_step"],
        )

        self.hours_left = self.config["episode_hours"]

        self.price_level = self.rng.randrange(len(self.config["electricity_prices"]))

        state: State = (self.battery_soc, self.hours_left, self.price_level)

        return state

    def step(self, action: int) -> tuple[State, float, bool]:
        if not 0 <= action < len(self.config["charge_powers_kw"]):
            raise ValueError(f"Invalid action: {action}")

        if (
            self.battery_soc is None
            or self.hours_left is None
            or self.price_level is None
        ):
            raise RuntimeError("Call reset() before step().")

        if self.hours_left <= 0:
            raise RuntimeError("Episode finished. Call reset().")

        charge_power = self.config["charge_powers_kw"][action]

        electricity_price = self.config["electricity_prices"][self.price_level]

        battery_capacity = self.config["battery_capacity_kwh"]

        available_capacity = ((100 - self.battery_soc) / 100) * battery_capacity

        charged_energy = min(charge_power, available_capacity)

        battery_soc_increase = (charged_energy / battery_capacity) * 100

        self.battery_soc += battery_soc_increase

        charging_cost = charged_energy * electricity_price

        reward = -charging_cost

        self.hours_left -= 1

        done = self.hours_left == 0

        if done:
            missing_soc = max(0, self.config["target_soc"] - self.battery_soc)

            missing_energy = (missing_soc / 100) * battery_capacity

            penalty = missing_energy * self.config["shortfall_penalty"]

            reward -= penalty
        else:
            self.price_level = self.rng.randrange(
                len(self.config["electricity_prices"])
            )

        next_state: State = (self.battery_soc, self.hours_left, self.price_level)
        return next_state, reward, done
