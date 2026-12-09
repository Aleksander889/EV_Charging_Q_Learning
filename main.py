from dataclasses import replace
from datetime import datetime
from pathlib import Path

import pandas

from config import CONFIG, TABLES_DIR, Config
from ev_charging.agent import QLearningAgent
from ev_charging.environment import EVChargingEnvironment, State
from plotting import plot_results

TRAINING_SEEDS = (5, 10, 15, 20, 25)
NUM_EPISODES = 100_000
RESET_AFTER_EPISODES = (10_000, 20_000)
EVALUATION_SEEDS = range(50_000, 51_000)
EARLY_CHECKPOINTS = (100, 500)
CHECKPOINT_INTERVAL = 1_000


def evaluate_agent(agent: QLearningAgent, env_config: Config) -> dict[str, int | float]:
    """Evaluate a greedy copy on the same scenarios at every checkpoint."""
    greedy_agent = QLearningAgent(agent.config)
    greedy_agent.q_table = {
        state: values.copy() for state, values in agent.q_table.items()
    }
    greedy_agent.epsilon = 0.0
    total_reward = 0.0
    targets_reached = 0

    for seed in EVALUATION_SEEDS:
        env = EVChargingEnvironment(replace(env_config, seed=seed))
        done = False
        while not done:
            action = greedy_agent.choose_action(env.state)
            _, reward, done = env.step(action)
            total_reward += reward
        if env.state.battery_percent >= env_config.target_battery_percent:
            targets_reached += 1

    return {
        "evaluation_episodes": len(EVALUATION_SEEDS),
        "mean_reward": total_reward / len(EVALUATION_SEEDS),
        "target_rate": targets_reached / len(EVALUATION_SEEDS),
    }


def save_results(results: pandas.DataFrame, path: Path) -> None:
    """Publish the finished CSV after the entire table has been written."""
    temporary_path = path.with_suffix(".csv.tmp")
    results.to_csv(temporary_path, index=False, encoding="utf-8-sig", mode="x")
    temporary_path.rename(path)


def train_agent(
    num_episodes: int,
    env: EVChargingEnvironment,
    agent: QLearningAgent,
    *,
    reset_after: tuple[int, ...] = (),
    results_dir: Path | None = None,
    variant: str = "training",
) -> dict[State, list[float]]:
    episode_rows: list[dict[str, int | float]] = []
    evaluation_rows: list[dict[str, int | float]] = []

    for episode in range(1, num_episodes + 1):
        if episode - 1 in reset_after:
            agent.epsilon = agent.config.epsilon_start
        env.reset()
        episode_reward = 0.0

        for _ in range(env.config.episode_hours):
            current_state = env.state
            action = agent.choose_action(current_state)
            next_state, reward, done = env.step(action=action)
            agent.calculate_q_value(
                current_state=current_state,
                next_state=next_state,
                action=action,
                done=done,
                reward=reward,
            )
            episode_reward += reward
            if done:
                break

        if results_dir is not None:
            episode_rows.append(
                {
                    "episode": episode,
                    "epsilon": agent.epsilon,
                    "total_reward": episode_reward,
                    "final_battery_percent": env.state.battery_percent,
                    "target_reached": env.state.battery_percent
                    >= env.config.target_battery_percent,
                }
            )
            if (
                episode in EARLY_CHECKPOINTS
                or episode % CHECKPOINT_INTERVAL == 0
                or episode == num_episodes
            ):
                evaluation_rows.append(
                    {"episode": episode, **evaluate_agent(agent, env.config)}
                )

        agent.decay_epsilon()

    if results_dir is not None:
        results_dir.mkdir(parents=True, exist_ok=False)
        q_rows: list[dict[str, float | int]] = [
            {
                "hours_left": state.hours_left,
                "battery_percent": state.battery_percent,
                "price_level": state.price_level,
                "action": action,
                "q_value": value,
            }
            for state, values in sorted(agent.q_table.items())
            for action, value in enumerate(values)
        ]
        for name, table in (
            ("training", pandas.DataFrame(episode_rows)),
            (
                "evaluation",
                pandas.DataFrame(evaluation_rows).assign(
                    alpha=agent.alpha,
                    gamma=agent.gamma,
                    epsilon_start=agent.config.epsilon_start,
                    epsilon_min=agent.config.epsilon_min,
                    epsilon_decay=agent.config.epsilon_decay,
                ),
            ),
            ("q_table", pandas.DataFrame(q_rows)),
        ):
            table.insert(0, "seed", agent.config.seed)
            table.insert(0, "variant", variant)
            save_results(table, results_dir / f"{name}.csv")

    return agent.q_table


def main() -> None:
    experiment_dir = TABLES_DIR / datetime.now().strftime("training_%Y%m%d_%H%M%S_%f")
    experiment_dir.mkdir(parents=True, exist_ok=False)

    common = replace(CONFIG, alpha=0.35, gamma=0.95)
    baseline = replace(common, epsilon_start=0.65, epsilon_min=0.65, epsilon_decay=1.0)
    decay = replace(common, epsilon_start=1.0, epsilon_min=0.05, epsilon_decay=0.9997)
    variants = (
        ("fixed_epsilon", baseline, ()),
        ("epsilon_decay", decay, ()),
        ("epsilon_decay_reset", decay, RESET_AFTER_EPISODES),
    )

    for variant, base_config, reset_after in variants:
        for seed in TRAINING_SEEDS:
            config = replace(base_config, seed=seed)
            run_dir = experiment_dir / f"{variant}_seed_{seed}"
            print(f"Training {variant} with seed {seed} ...", flush=True)
            train_agent(
                NUM_EPISODES,
                EVChargingEnvironment(config),
                QLearningAgent(config),
                reset_after=reset_after,
                results_dir=run_dir,
                variant=variant,
            )
            print(f"Results saved to {run_dir}", flush=True)
            plot_results(experiment_dir)

if __name__ == "__main__":
    main()
