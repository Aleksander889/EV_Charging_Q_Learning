from dataclasses import dataclass
from pathlib import Path


@dataclass
class Config:
    battery_capacity_kwh: float
    target_battery_percent: int
    min_start_battery_percent: int
    max_start_battery_percent: int
    battery_percent_step: int
    episode_hours: int
    charge_powers_kw: tuple[int, ...]
    electricity_prices: tuple[float, ...]
    shortfall_penalty: float
    seed: int
    num_actions: int
    alpha: float
    gamma: float
    epsilon_start: float
    epsilon_min: float
    epsilon_decay: float


BASE_DIR: Path = Path(__file__).resolve().parent
RESULTS_DIR: Path = BASE_DIR / "results"
FIGURES_DIR: Path = RESULTS_DIR / "figures"
TABLES_DIR: Path = RESULTS_DIR / "tables"

CONFIG = Config(
    battery_capacity_kwh=60.0,
    target_battery_percent=80,
    min_start_battery_percent=20,
    max_start_battery_percent=70,
    battery_percent_step=5,
    episode_hours=12,
    charge_powers_kw=(0, 3, 6),
    electricity_prices=(0.60, 1.40, 2.80),
    shortfall_penalty=10.0,
    seed=1,
    num_actions=3,
    alpha=0.35,
    gamma=0.35,
    epsilon_start=1.0,
    epsilon_min=0.05,
    epsilon_decay=0.9997,
)
