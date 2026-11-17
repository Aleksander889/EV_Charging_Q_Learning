import random
from config import CONFIG
from environment import EVChargingEnvironment
from q_learning import QLearningAgent


def main() -> None:
    agent = QLearningAgent(CONFIG, CONFIG["seed"])
    print("Q-verdier:", agent.get_q_values(state))
    print("Q-tabell:", agent.q_table)
    env = EVChargingEnvironment(CONFIG, CONFIG["seed"])
    state = env.reset()
    total_reward = 0.0

    print("Starttilstand: ", state)

    rng = random.Random(CONFIG["seed"])

    for hour in range(CONFIG["episode_hours"]):
        action = rng.randrange(len(CONFIG["charge_powers_kw"]))
        charge_power = CONFIG["charge_powers_kw"][action]
        electricity_price = CONFIG["electricity_prices"][state[2]]
        next_state, reward, done = env.step(action)
        total_reward += reward

        print(
            f"Time {hour + 1}: "
            f"Action = {action}, "
            f"Power = {charge_power}kW, "
            f"Price = {electricity_price:.2f}kr/kWh, "
            f"SOC = {next_state[0]:.1f}% "
            f"Reward = {reward:.2f}, "
            f"Done = {done}"
        )

        state = next_state

        if done:
            break

    print("Total reward:", round(total_reward, 2))


if __name__ == "__main__":
    main()
