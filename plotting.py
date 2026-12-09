from pathlib import Path


import matplotlib.pyplot as plt

import pandas
from matplotlib.figure import Figure
from matplotlib.axes import Axes

from config import FIGURES_DIR


VARIANT_LABELS = {
    "fixed_epsilon": "Fast ε",
    "epsilon_decay": "ε-decay",
    "epsilon_decay_reset": "ε-decay med reset",
}


def save_figure(figure: Figure, figures_dir: Path, name: str) -> None:
    figures_dir.mkdir(parents=True, exist_ok=True)
    figure.savefig(figures_dir / f"{name}.png", dpi=180)
    figure.savefig(figures_dir / f"{name}.svg")
    plt.close(figure)


def plot_learning_curves(evaluation: pandas.DataFrame, figures_dir: Path) -> None:
    """Show early target achievement and later greedy reward across training seeds."""
    figure = plt.figure(figsize=(11, 4.5), layout="constrained")
    early_axis: Axes = figure.add_subplot(1, 2, 1)
    late_axis: Axes = figure.add_subplot(1, 2, 2)
    
    for variant, rows in evaluation.groupby("variant", sort=False):
        means = rows.groupby("episode")[["target_rate", "mean_reward"]].mean()
        early = means.loc[:5_000]
        late = means.loc[10_000:]
        if early.empty:
            early = means
        if late.empty:
            late = means

        label = VARIANT_LABELS.get(str(variant), str(variant))
        early_axis.plot(early.index, early["target_rate"] * 100, marker=".", label=label)
        late_axis.plot(late.index, late["mean_reward"], label=label)

    early_axis.set(xlabel="Treningsepisoder", ylabel="Nådde batterimålet (%)", ylim=(0, 105))
    late_axis.set(xlabel="Treningsepisoder", ylabel="Gjennomsnittlig episodebelønning")
    early_axis.legend()
    figure.suptitle("Greedy-evaluering under trening · gjennomsnitt over treningsseeds")
    save_figure(figure, figures_dir, "01_laeringskurver")


def plot_final_results(
    evaluation: pandas.DataFrame, figures_dir: Path, terminal_bonus: float
) -> None:
    """At full target achievement, mean cost equals bonus minus mean reward."""
    final_episode: int = int(evaluation["episode"].max())
    final = evaluation.loc[evaluation["episode"] == final_episode].copy()
    use_cost = final["target_rate"].eq(1.0).all()
    if use_cost:
        final["result"] = terminal_bonus - final["mean_reward"]
        ylabel = "Gjennomsnittlig ladekostnad per episode"
        name = "02_ladekostnad_per_seed"
    else:
        final["result"] = final["mean_reward"]
        ylabel = "Gjennomsnittlig episodebelønning"
        name = "02_belonning_per_seed"

    figure, axis = plt.subplots(figsize=(8, 4.5), layout="constrained")
    seeds = sorted(final["seed"].unique())
    positions = list(range(len(seeds) + 1))
    for variant, rows in final.groupby("variant", sort=False):
        values = rows.set_index("seed")["result"].reindex(seeds)
        label = VARIANT_LABELS.get(str(variant), str(variant))
        axis.plot(positions[:-1], values, marker="o", linestyle="none", label=label)
        color = axis.lines[-1].get_color()
        spread = values.std() if values.count() > 1 else None
        axis.errorbar(positions[-1], values.mean(), yerr=spread, fmt="D", capsize=4, color=color)

    axis.set_xticks(positions, [str(seed) for seed in seeds] + ["Snitt ± SD"])
    axis.set(xlabel="Treningsseed", ylabel=ylabel, title=f"Sluttevaluering etter {final_episode:,} episoder")
    axis.legend()
    save_figure(figure, figures_dir, name)


def plot_policy_choices(q_table: pandas.DataFrame, figures_dir: Path) -> None:
    """Count policies choosing action 1 (3 kW) at 75 percent battery."""
    rows = q_table.loc[q_table["battery_percent"] == 75].sort_values("action")
    if rows.empty:
        raise ValueError("No Q-values found for 75 percent battery.")

    # The agent selects the first action when several actions have the same value.
    state_columns = ["variant", "seed", "price_level", "hours_left"]
    best_rows = rows.groupby(state_columns)["q_value"].idxmax()
    choices = rows.loc[best_rows].copy()
    choices["charge_at_3_kw"] = choices["action"] == 1
    counts = choices.groupby(["price_level", "hours_left"])["charge_at_3_kw"].sum()
    grid = counts.unstack("hours_left", fill_value=0).fillna(0)
    grid = grid.sort_index(axis="columns", ascending=False)
    policy_count = len(q_table[["variant", "seed"]].drop_duplicates())

    figure, axis = plt.subplots(figsize=(9, 3.5), layout="constrained")
    axis.imshow(grid, cmap="Blues", vmin=0, vmax=policy_count, aspect="auto")
    counts_by_state = grid.to_numpy(dtype="int64")
    for row in range(len(grid.index)):
        for column in range(len(grid.columns)):
            count = int(counts_by_state[row, column])
            color = "white" if count > policy_count / 2 else "black"
            axis.text(column, row, str(count), ha="center", va="center", color=color)

    axis.set_xticks(range(len(grid.columns)), grid.columns)
    axis.set_yticks(range(len(grid.index)), grid.index)
    axis.set(xlabel="Timer til avreise", ylabel="Prisnivå (0 = lavest)")
    axis.set_title(f"Antall av {policy_count} policyer som velger 3 kW ved 75 % batteri")
    save_figure(figure, figures_dir, "03_ladevalg_ved_75_prosent")


def plot_results(
    experiment_dir: Path, figures_dir: Path = FIGURES_DIR, *, terminal_bonus: float = 100.0
) -> None:
    """Read the saved evaluation and Q-tables for one experiment."""
    evaluation_tables: list[pandas.DataFrame] = []
    q_tables: list[pandas.DataFrame] = []
    for path in sorted(experiment_dir.glob("*/evaluation.csv")):
        evaluation_tables.append(pandas.read_csv(path))
        q_tables.append(pandas.read_csv(path.with_name("q_table.csv")))

    if not evaluation_tables:
        raise FileNotFoundError(f"No evaluation.csv files in {experiment_dir}")

    evaluation = pandas.concat(evaluation_tables, ignore_index=True)
    q_table = pandas.concat(q_tables, ignore_index=True)
    plot_learning_curves(evaluation, figures_dir)
    plot_final_results(evaluation, figures_dir, terminal_bonus)
    plot_policy_choices(q_table, figures_dir)
