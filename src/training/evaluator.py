"""評価モジュール"""
from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

import torch

from ..kuhn_poker import KuhnPoker

if TYPE_CHECKING:
    from ..agents.deepnash_agent import DeepNashAgent


class Agent(Protocol):
    """エージェントのプロトコル"""

    def act(self, obs: dict) -> tuple[int, ...]: ...


def evaluate_by_random_agent(
    target_agent: DeepNashAgent,
    standard_agent: Agent,
    num_trials: int = 20,
    num_episodes: int = 1000,
    num_cards: int = 3,
) -> dict[str, float]:
    """対戦によるエージェント評価

    Args:
        target_agent: 評価対象のエージェント
        standard_agent: 対戦相手（RandomAgent, OptimalAgentなど）
        num_trials: 試行回数
        num_episodes: 1試行あたりのエピソード数
        num_cards: カード枚数

    Returns:
        評価結果（mean_1, std_1, mean_2, std_2）
    """
    import numpy as np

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

    return {
        "mean_1": mean_return_1,
        "std_1": std_return_1,
        "mean_2": mean_return_2,
        "std_2": std_return_2,
    }


def normalize_eval(eval_dict: dict[str, float]) -> dict[str, float]:
    """評価結果を正規化（float型に変換）"""
    return {
        "mean_1": float(eval_dict["mean_1"]),
        "std_1": float(eval_dict["std_1"]),
        "mean_2": float(eval_dict["mean_2"]),
        "std_2": float(eval_dict["std_2"]),
    }


def evaluate(
    target_agent: DeepNashAgent,
    random_agent: Agent,
    optimal_agent: Agent | None,
    eval_trials: int,
    eval_episodes: int,
    skip_random: bool = False,
    num_cards: int = 3,
) -> tuple[dict[str, float] | None, dict[str, float] | None]:
    """エージェントを評価

    Args:
        target_agent: 評価対象のエージェント
        random_agent: RandomAgent
        optimal_agent: OptimalAgent（Noneの場合スキップ）
        eval_trials: 試行回数
        eval_episodes: 1試行あたりのエピソード数
        skip_random: RandomAgent評価をスキップするか
        num_cards: カード枚数

    Returns:
        (random_eval, optimal_eval) のタプル
    """
    random_eval = None
    if not skip_random:
        random_eval = evaluate_by_random_agent(
            target_agent,
            random_agent,
            num_trials=eval_trials,
            num_episodes=eval_episodes,
            num_cards=num_cards,
        )
        random_eval = normalize_eval(random_eval)

    optimal_eval = None
    if optimal_agent is not None:
        optimal_eval = evaluate_by_random_agent(
            target_agent,
            optimal_agent,
            num_trials=eval_trials,
            num_episodes=eval_episodes,
            num_cards=num_cards,
        )
        optimal_eval = normalize_eval(optimal_eval)

    return random_eval, optimal_eval
