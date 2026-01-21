"""軌跡収集モジュール"""
from __future__ import annotations

import math
from concurrent.futures import ProcessPoolExecutor
from typing import TYPE_CHECKING

import numpy as np
import torch

from ..kuhn_poker import KuhnPoker
from ..networks import Net

if TYPE_CHECKING:
    from ..agents.deepnash_agent import DeepNashAgent


def _select_action(action_idx: int, legal_actions: list[int]) -> int:
    """ネットワーク出力のインデックスを実際のアクションに変換"""
    if action_idx == 0:
        return 0 if 0 in legal_actions else 2
    return 1 if 1 in legal_actions else 3


def collect_trajectories_serial(
    target_agent: DeepNashAgent, env: KuhnPoker, min_steps: int
) -> list[list[dict]]:
    """シリアルに軌跡を収集

    Args:
        target_agent: 行動選択に使用するエージェント
        env: 環境
        min_steps: 最小収集ステップ数

    Returns:
        軌跡のリスト
    """
    trajectories = []
    steps = 0
    while steps < min_steps:
        trajectory = []
        env.reset()
        done = False
        while not done:
            obs = env.get_observe()
            action, action_prob = target_agent.act(obs)
            r1, r2, done = env.step(action)
            trajectory.append(
                {
                    "player": obs["player"],
                    "time": obs["time"],
                    "observe": obs["observe"],
                    "action": action,
                    "action_prob": action_prob,
                    "reward": (r1, r2),
                    "done": done,
                }
            )
        trajectories.append(trajectory)
        steps += len(trajectory)
    return trajectories


def _collect_trajectories_with_net(
    net: Net, min_steps: int, num_envs: int, num_cards: int = 3
) -> list[list[dict]]:
    """ネットワークを使って複数環境で軌跡を収集"""
    envs = [KuhnPoker(num_cards=num_cards) for _ in range(num_envs)]
    trajectories: list[list[dict]] = []
    steps = 0
    active: list[list[dict]] = [[] for _ in range(num_envs)]
    active_mask = [True for _ in range(num_envs)]
    device = next(net.parameters()).device

    while True:
        # min_steps以上収集したら新しいエピソードを開始しないが、進行中のものは完了させる
        if steps >= min_steps and not any(active_mask):
            break

        obs_batch = []
        obs_cache = []
        env_indices = []
        for idx, env in enumerate(envs):
            if not active_mask[idx]:
                continue
            obs = env.get_observe()
            obs_cache.append(obs)
            obs_batch.append(obs["observe"])
            env_indices.append(idx)

        if not env_indices:
            break

        obs_tensor = torch.tensor(np.array(obs_batch, dtype=np.float32), device=device)
        with torch.no_grad():
            prob, _, _, _ = net(obs_tensor)
            action_indices = torch.multinomial(prob, 1).squeeze(1).cpu().numpy()
            prob_cpu = prob.cpu().numpy()

        for local_idx, env_idx in enumerate(env_indices):
            obs = obs_cache[local_idx]
            action_idx = int(action_indices[local_idx])
            action = _select_action(action_idx, obs["legal_actions"])
            r1, r2, done = envs[env_idx].step(action)
            active[env_idx].append(
                {
                    "player": obs["player"],
                    "time": obs["time"],
                    "observe": obs["observe"],
                    "action": action,
                    "action_prob": prob_cpu[local_idx].tolist(),
                    "reward": (r1, r2),
                    "done": done,
                }
            )
            if done:
                trajectories.append(active[env_idx])
                steps += len(active[env_idx])
                active[env_idx] = []
                if steps >= min_steps:
                    active_mask[env_idx] = False
                else:
                    envs[env_idx].reset()

    return trajectories


def collect_trajectories_vectorized(
    target_agent: DeepNashAgent, min_steps: int, num_envs: int, num_cards: int = 3
) -> list[list[dict]]:
    """ベクトル化された軌跡収集

    Args:
        target_agent: 行動選択に使用するエージェント
        min_steps: 最小収集ステップ数
        num_envs: 環境数
        num_cards: カード枚数

    Returns:
        軌跡のリスト
    """
    return _collect_trajectories_with_net(target_agent.net, min_steps, num_envs, num_cards)


def _collect_trajectories_worker(
    min_steps: int,
    state_dict: dict,
    seed: int,
    num_envs: int,
    num_cards: int = 3,
) -> list[list[dict]]:
    """ワーカープロセスで軌跡を収集"""
    import random
    random.seed(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(1)

    net = Net(num_cards=num_cards)
    net.load_state_dict(state_dict)
    net.eval()
    return _collect_trajectories_with_net(net, min_steps, num_envs, num_cards)


def collect_trajectories_parallel(
    target_agent: DeepNashAgent,
    min_steps: int,
    num_workers: int,
    num_envs: int,
    seed: int,
    iteration: int,
    executor: ProcessPoolExecutor,
    num_cards: int = 3,
) -> list[list[dict]]:
    """並列で軌跡を収集

    Args:
        target_agent: 行動選択に使用するエージェント
        min_steps: 最小収集ステップ数
        num_workers: ワーカー数
        num_envs: 環境数/ワーカー
        seed: 乱数シード
        iteration: 現在のイテレーション
        executor: ProcessPoolExecutor
        num_cards: カード枚数

    Returns:
        軌跡のリスト
    """
    steps_per_worker = math.ceil(min_steps / num_workers)
    state_dict = {k: v.detach().cpu() for k, v in target_agent.net.state_dict().items()}
    futures = []
    for worker_idx in range(num_workers):
        worker_seed = seed + iteration * 1000 + worker_idx
        futures.append(
            executor.submit(
                _collect_trajectories_worker,
                steps_per_worker,
                state_dict,
                worker_seed,
                num_envs,
                num_cards,
            )
        )
    trajectories: list[list[dict]] = []
    for future in futures:
        trajectories.extend(future.result())
    return trajectories


def collect_trajectories(
    target_agent: DeepNashAgent,
    env: KuhnPoker,
    min_steps: int,
    vectorized_envs: int = 1,
    collect_workers: int = 1,
    seed: int = 0,
    iteration: int = 0,
    executor: ProcessPoolExecutor | None = None,
    num_cards: int = 3,
) -> list[list[dict]]:
    """軌跡を収集（自動的に最適な方法を選択）

    Args:
        target_agent: 行動選択に使用するエージェント
        env: 環境
        min_steps: 最小収集ステップ数
        vectorized_envs: ベクトル化された環境数
        collect_workers: 並列ワーカー数
        seed: 乱数シード
        iteration: 現在のイテレーション
        executor: ProcessPoolExecutor（collect_workers > 1の場合必須）
        num_cards: カード枚数

    Returns:
        軌跡のリスト
    """
    if collect_workers > 1:
        if executor is None:
            raise ValueError("ProcessPoolExecutor required for collect_workers > 1.")
        return collect_trajectories_parallel(
            target_agent,
            min_steps,
            collect_workers,
            vectorized_envs,
            seed,
            iteration,
            executor,
            num_cards,
        )
    if vectorized_envs > 1:
        return collect_trajectories_vectorized(target_agent, min_steps, vectorized_envs, num_cards)
    return collect_trajectories_serial(target_agent, env, min_steps)
