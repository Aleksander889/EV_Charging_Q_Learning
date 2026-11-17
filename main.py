import random

from config import CONFIG
from ev_charging.agent import QLearningAgent
from ev_charging.environment import EVChargingEnvironment


def main() -> None:
    env = EVChargingEnvironment(CONFIG, CONFIG.seed)
    agent = QLearningAgent(CONFIG, CONFIG.seed)
    state = env.reset()
    total_reward = 0.0

    print("Starttilstand: ", state)
    print("Q-verdier:", agent.get_q_values(state))
    print("Q-tabell:", agent.q_table)

    rng = random.Random(CONFIG.seed)

    for hour in range(CONFIG.episode_hours):
        action = rng.randrange(len(CONFIG.charge_powers_kw))
        charge_power = CONFIG.charge_powers_kw[action]
        electricity_price = CONFIG.electricity_prices[state.price_level]
        next_state, reward, done = env.step(action)
        total_reward += reward

        print(
            f"Time {hour + 1}: "
            f"Action = {action}, "
            f"Power = {charge_power}kW, "
            f"Price = {electricity_price:.2f}kr/kWh, "
            f"battery = {next_state.battery_percent:.1f}% "
            f"Reward = {reward:.2f}, "
            f"Done = {done}"
        )

        state = next_state

        if done:
            break

    print("Total reward:", round(total_reward, 2))


if __name__ == "__main__":
    main()
