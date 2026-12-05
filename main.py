from config import CONFIG
from ev_charging.agent import QLearningAgent
from ev_charging.environment import EVChargingEnvironment, State


def main() -> None:
    env = EVChargingEnvironment()
    agent = QLearningAgent(config=CONFIG)
    total_reward = 0.0

    for _ in range(70000):
        current_state: State = env.reset()
        for _ in range(CONFIG.episode_hours):
            action = agent.choose_action(current_state)
            next_state, reward, done = env.step(
                current_state=current_state,
                action=action,
            )

            agent.calculate_q_value(
                current_state=current_state,
                action=action,
                next_state=next_state,
                done=done,
                reward=reward,
            )

            total_reward += reward
            current_state = next_state
            if done:
                break

    for state, rewards in sorted(agent.q_table.items()):

        print(f"State: {state} -> Rewards: {rewards}")


if __name__ == "__main__":
    main()
