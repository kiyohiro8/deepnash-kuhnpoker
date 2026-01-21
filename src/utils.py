import torch
import numpy as np

from .kuhn_poker import KuhnPoker


def playout(cards, agent1, agent2):
    env = KuhnPoker(debug_cards=cards)
    done = False
    while not done:
        observation = env.get_observe()
        if observation["player"] == 1:
            action, _ = agent1.act(observation)
        else:
            action, _ = agent2.act(observation)
        r1, r2, done = env.step(action)
        print(observation["observe"], observation["player"], action, r1, r2)
    return r1, r2


def evaluate_by_random_agent(target_agent, standard_agent, num_trials=20, num_episodes=1000, num_cards=3):
    env = KuhnPoker(num_cards=num_cards)
    # player1としての評価
    mean_returns = []
    for _ in range(num_trials):
        returns = []
        for _ in range(num_episodes):
            done = False
            env.reset()
            total_reward = 0
            while not done:
                obs = env.get_observe()
                if obs["player"] == 1:
                    with torch.no_grad():
                        action, _ = target_agent.act(obs)
                else:
                    action, _ = standard_agent.act(obs)
                r1, r2, done = env.step(action)
                total_reward += r1
            returns.append(total_reward)
        mean_returns.append(np.mean(returns))
    mean_return_1 = np.mean(mean_returns)
    std_return_1 = np.std(mean_returns)
    # player2としての評価
    mean_returns = []
    for _ in range(num_trials):
        returns = []
        for _ in range(num_episodes):
            done = False
            env.reset()
            total_reward = 0
            while not done:
                obs = env.get_observe()
                if obs["player"] == 2:
                    with torch.no_grad():
                        action, _ = target_agent.act(obs)
                else:
                    action, _ = standard_agent.act(obs)
                r1, r2, done = env.step(action)
                total_reward += r2
            returns.append(total_reward)
        mean_returns.append(np.mean(returns))
    mean_return_2 = np.mean(mean_returns)
    std_return_2 = np.std(mean_returns)
    result = {
        "mean_1": mean_return_1,
        "std_1": std_return_1,
        "mean_2": mean_return_2,
        "std_2": std_return_2
    }
    return result
