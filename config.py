from typing import TypedDict

class Config(TypedDict):
  battery_capacity_kwh: float
  target_soc: int
  min_start_soc: int
  max_start_soc: int
  soc_step: int
  episode_hours: int
  charge_powers_kw: tuple[int, ...]
  electricity_prices: tuple[float, ...]
  shortfall_penalty: float
  seed: int

CONFIG: Config = {
  "battery_capacity_kwh": 60.0,
  "target_soc": 80,
  "min_start_soc": 20,
  "max_start_soc": 70,
  "soc_step": 5,
  "episode_hours": 12,
  "charge_powers_kw": (0, 3, 6),
  "electricity_prices": (0.60, 1.40, 2.80),
  "shortfall_penalty": 10.0,
  "seed": 5,
}