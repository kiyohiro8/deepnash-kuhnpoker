"""DeepNashエージェント"""
from __future__ import annotations

import copy
import random
from typing import Any

import numpy as np
import numpy.typing as npt
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..losses import get_loss_nerd
from ..networks import Net
from ..types import BatchDict, Observation, Timestep, TrainingState


class DeepNashAgent:
    """DeepNashアルゴリズムを用いたエージェント

    R-NaD (Regularized Nash Dynamics) に基づく学習を行う。
    """

    def __init__(self, num_cards: int = 3) -> None:
        """
        Args:
            num_cards: カード枚数（デフォルト: 3）
        """
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.num_cards = num_cards

        # ネットワーク初期化
        self.net = Net(num_cards=num_cards).to(self.device)
        self.target_net = Net(num_cards=num_cards).to(self.device)
        self.target_net.load_state_dict(self.net.state_dict())
        self.reg_net = Net(num_cards=num_cards).to(self.device)
        self.reg_net.load_state_dict(self.net.state_dict())
        self.reg_net_old = Net(num_cards=num_cards).to(self.device)
        self.reg_net_old.load_state_dict(self.net.state_dict())

        # パラメータ設定
        self.optimizer = torch.optim.Adam(
            self.net.parameters(), lr=3e-4, betas=(0.0, 0.999)
        )
        self.batch_size = 512
        self.eta = 0.5  # reward transformation用の正則化パラメータ
        self.max_rho = 1.0  # V-trace ρの上限
        self.max_c = 1.0  # V-trace cの上限
        self.delta_m = 50  # 反復回数
        self.max_grad_value = 10000  # 勾配クリッピング値
        self.max_advantage = 10000  # NeuRDのクリッピング値
        self.beta = 2.0  # NeuRDの閾値
        self.epsilon = 1e-8  # 数値安定性用
        self.tau = 0.5  # target network更新率

    def act(self, obs_dict: Observation) -> tuple[int, npt.NDArray[np.float32]]:
        """観測に基づいて行動を選択

        Args:
            obs_dict: 観測情報

        Returns:
            (選択した行動, 行動確率)
        """
        observe = torch.FloatTensor(obs_dict["observe"]).unsqueeze(0).to(self.device)
        legal_actions = obs_dict["legal_actions"]
        with torch.no_grad():
            prob, _, _, _ = self.net(observe)
            action = int(torch.multinomial(prob, 1).item())
        if action == 0:
            return (
                list(set([0, 2]) & set(legal_actions))[0],
                prob.squeeze(0).cpu().numpy(),
            )
        elif action == 1:
            return (
                list(set([1, 3]) & set(legal_actions))[0],
                prob.squeeze(0).cpu().numpy(),
            )
        else:
            raise ValueError("invalid action")

    def learn(self, trajectories: list[list[Timestep]]) -> None:
        """軌跡から学習を行う

        Args:
            trajectories: 軌跡のリスト
        """
        for n in range(self.delta_m):
            alpha = min(1, 2 * n / self.delta_m)

            replays: list[dict[str, Any]] = []
            temp_trajectories = copy.deepcopy(trajectories)
            for trajectory in temp_trajectories:
                replays.extend(self._calc_vtrace(trajectory, alpha))

            batch = self._make_batch(replays)
            self._update(batch)

        self.reg_net_old.load_state_dict(self.reg_net.state_dict())
        self.reg_net.load_state_dict(self.target_net.state_dict())

    def _calc_vtrace(
        self, trajectory: list[Timestep], alpha: float
    ) -> list[dict[str, Any]]:
        """V-trace計算の主要部分"""
        num_timesteps = len(trajectory)
        v1 = torch.zeros(num_timesteps + 1, device=self.device)
        v2 = torch.zeros(num_timesteps + 1, device=self.device)
        Vnext1 = torch.zeros(num_timesteps + 1, device=self.device)
        Vnext2 = torch.zeros(num_timesteps + 1, device=self.device)
        rhat1 = torch.zeros(num_timesteps + 1, device=self.device)
        rhat2 = torch.zeros(num_timesteps + 1, device=self.device)
        xi1 = torch.ones(num_timesteps + 1, device=self.device)
        xi2 = torch.ones(num_timesteps + 1, device=self.device)

        obs_batch = torch.tensor(
            np.array([h["observe"] for h in trajectory], dtype=np.float32),
            device=self.device,
        )
        action_indices = [0 if h["action"] in (0, 2) else 1 for h in trajectory]
        action_idx_tensor = torch.tensor(
            action_indices, device=self.device, dtype=torch.long
        )
        mu_batch = torch.tensor(
            np.array([h["action_prob"] for h in trajectory], dtype=np.float32),
            device=self.device,
        )
        rewards = torch.tensor(
            np.array([h["reward"] for h in trajectory], dtype=np.float32),
            device=self.device,
        )
        players = [h["player"] for h in trajectory]
        players_tensor = torch.tensor(players, device=self.device, dtype=torch.long)

        with torch.inference_mode():
            action_prob, v_target, _, _ = self.target_net(obs_batch)
            action_prob_reg, _, _, _ = self.reg_net(obs_batch)
            action_prob_reg_old, _, _, _ = self.reg_net_old(obs_batch)

        v_target = v_target.squeeze(1)
        pi_reg_mix = alpha * action_prob_reg + (1 - alpha) * action_prob_reg_old
        log_ratio = torch.log(action_prob + self.epsilon) - torch.log(
            pi_reg_mix + self.epsilon
        )
        action_idx_col = action_idx_tensor.unsqueeze(1)
        log_ratio_action = log_ratio.gather(1, action_idx_col).squeeze(1)
        pi_a = action_prob.gather(1, action_idx_col).squeeze(1)
        mu_a = mu_batch.gather(1, action_idx_col).squeeze(1)
        ratio = pi_a / (mu_a + self.epsilon)

        sign = torch.where(players_tensor == 1, -1.0, 1.0).to(rewards.dtype)
        adjust = torch.stack([sign, -sign], dim=1)
        transformed_rewards = rewards + self.eta * log_ratio_action.unsqueeze(1) * adjust

        # 型アノテーション用にキャストしておく
        trajectory_dicts: list[dict[str, Any]] = list(trajectory)  # type: ignore[arg-type]

        for i in range(num_timesteps - 1, -1, -1):
            h = trajectory_dicts[i]
            action_idx = action_indices[i]
            mu_a_i = mu_a[i]
            ratio_i = ratio[i]
            log_ratio_i = log_ratio[i]
            log_ratio_action_i = log_ratio_action[i]
            v_target_i = v_target[i]
            transformed_r1 = transformed_rewards[i, 0]
            transformed_r2 = transformed_rewards[i, 1]

            if players[i] == 1:
                rho = torch.clamp(ratio_i * xi1[i + 1], max=self.max_rho)
                c = torch.clamp(ratio_i * xi1[i + 1], max=self.max_c)
                delta_v1 = rho * (
                    transformed_r1 + ratio_i * rhat1[i + 1] + Vnext1[i + 1] - v_target_i
                )
                v1[i] = v_target_i + delta_v1 + c * (v1[i + 1] - Vnext1[i + 1])
                Vnext1[i] = v_target_i
                rhat1[i] = 0.0
                xi1[i] = 1.0

                v2[i] = v2[i + 1]
                Vnext2[i] = Vnext2[i + 1]
                rhat2[i] = transformed_r2 + ratio_i * rhat2[i + 1]
                xi2[i] = ratio_i * xi2[i + 1]

                q_a = self._compute_q_values(
                    v_target_i,
                    log_ratio_i,
                    log_ratio_action_i,
                    mu_a_i,
                    ratio_i,
                    transformed_r1,
                    rhat1[i + 1],
                    v1[i + 1],
                    action_idx,
                )
            else:
                rho = torch.clamp(ratio_i * xi2[i + 1], max=self.max_rho)
                c = torch.clamp(ratio_i * xi2[i + 1], max=self.max_c)
                delta_v2 = rho * (
                    transformed_r2 + ratio_i * rhat2[i + 1] + Vnext2[i + 1] - v_target_i
                )
                v2[i] = v_target_i + delta_v2 + c * (v2[i + 1] - Vnext2[i + 1])
                Vnext2[i] = v_target_i
                rhat2[i] = 0.0
                xi2[i] = 1.0

                v1[i] = v1[i + 1]
                Vnext1[i] = Vnext1[i + 1]
                rhat1[i] = transformed_r1 + ratio_i * rhat1[i + 1]
                xi1[i] = ratio_i * xi1[i + 1]

                q_a = self._compute_q_values(
                    v_target_i,
                    log_ratio_i,
                    log_ratio_action_i,
                    mu_a_i,
                    ratio_i,
                    transformed_r2,
                    rhat2[i + 1],
                    v2[i + 1],
                    action_idx,
                )

            # CPU上で保存
            h["q_a"] = q_a.detach().cpu().numpy()
            h["value"] = (v1[i].detach().cpu().item(), v2[i].detach().cpu().item())
            h["action_idx"] = action_idx

        return trajectory_dicts

    def _compute_q_values(
        self,
        v_target: torch.Tensor,
        log_ratio: torch.Tensor,
        log_ratio_action: torch.Tensor,
        mu_a: torch.Tensor,
        ratio: torch.Tensor,
        reward: torch.Tensor,
        r_hat_next: torch.Tensor,
        v_next: torch.Tensor,
        action_idx: int,
    ) -> torch.Tensor:
        """論文の式（補足資料100-101行目）に基づくQ推定"""
        one_hot_action = torch.zeros_like(log_ratio, device=self.device)
        one_hot_action[action_idx] = 1.0
        correction = (
            reward
            + self.eta * log_ratio_action
            + ratio * (r_hat_next + v_next)
            - v_target
        )
        q_a = (
            -self.eta * log_ratio
            + one_hot_action * (correction / (mu_a + self.epsilon))
            + v_target
        )
        return q_a

    def _make_batch(self, replays: list[dict[str, Any]]) -> BatchDict:
        """リプレイデータからバッチを作成"""
        random.shuffle(replays)
        mini_batch_size = min(self.batch_size, len(replays))
        replays = replays[:mini_batch_size]

        v1s: list[list[float]] = []
        v2s: list[list[float]] = []
        q_v1s: list[npt.NDArray[np.float32]] = []
        q_v2s: list[npt.NDArray[np.float32]] = []
        obs1: list[npt.NDArray[np.float32]] = []
        obs2: list[npt.NDArray[np.float32]] = []
        act1: list[int] = []
        act2: list[int] = []
        p1_count = 0

        for r in replays:
            if r["player"] == 1:
                v = r["value"][0]
                q_v = r["q_a"]
                obs = r["observe"]
                act = r["action_idx"]
                v1s.append([v])
                q_v1s.append(q_v)
                obs1.append(obs)
                act1.append(act)
                p1_count += 1
            else:
                v = r["value"][1]
                q_v = r["q_a"]
                obs = r["observe"]
                act = r["action_idx"]
                v2s.append([v])
                q_v2s.append(q_v)
                obs2.append(obs)
                act2.append(act)

        p_i = p1_count / len(replays)

        # リストをまずnumpy配列に変換してからテンソルに変換
        batch_dict: BatchDict = {
            "v1": torch.FloatTensor(np.array(v1s, dtype=np.float32)),
            "v2": torch.FloatTensor(np.array(v2s, dtype=np.float32)),
            "q_v1": torch.FloatTensor(np.array(q_v1s, dtype=np.float32)),
            "q_v2": torch.FloatTensor(np.array(q_v2s, dtype=np.float32)),
            "obs1": torch.FloatTensor(np.array(obs1, dtype=np.float32)),
            "obs2": torch.FloatTensor(np.array(obs2, dtype=np.float32)),
            "action1": torch.LongTensor(np.array(act1, dtype=np.int64)),
            "action2": torch.LongTensor(np.array(act2, dtype=np.int64)),
            "p_i": p_i,
        }

        # 空のバッチをチェック
        if not v1s:
            batch_dict["v1"] = torch.zeros((0, 1), dtype=torch.float32)
            batch_dict["q_v1"] = torch.zeros((0, 2), dtype=torch.float32)
            batch_dict["obs1"] = (
                torch.zeros((0, *obs1[0].shape), dtype=torch.float32)
                if obs1
                else torch.zeros((0, 0))
            )
            batch_dict["action1"] = torch.zeros(0, dtype=torch.int64)

        if not v2s:
            batch_dict["v2"] = torch.zeros((0, 1), dtype=torch.float32)
            batch_dict["q_v2"] = torch.zeros((0, 2), dtype=torch.float32)
            batch_dict["obs2"] = (
                torch.zeros((0, *obs2[0].shape), dtype=torch.float32)
                if obs2
                else torch.zeros((0, 0))
            )
            batch_dict["action2"] = torch.zeros(0, dtype=torch.int64)

        return batch_dict

    def _update(self, replay_dict: BatchDict) -> None:
        """バッチを使ってネットワークを更新"""
        # データをデバイスに移動
        v1 = replay_dict["v1"].to(self.device)
        v2 = replay_dict["v2"].to(self.device)
        q_v1 = replay_dict["q_v1"].to(self.device)
        q_v2 = replay_dict["q_v2"].to(self.device)
        obs1 = replay_dict["obs1"].to(self.device)
        obs2 = replay_dict["obs2"].to(self.device)

        value_loss = torch.tensor(0.0, device=self.device)
        policy_loss = torch.tensor(0.0, device=self.device)

        if obs1.numel() > 0:
            prob1, pred_v1, _, logit1 = self.net(obs1)
            value_loss = value_loss + F.mse_loss(pred_v1, v1)
            valid1 = torch.ones(prob1.size(0), device=self.device)
            player_ids1 = torch.zeros_like(valid1)
            legal_actions1 = torch.ones_like(prob1)
            is_correction1 = torch.ones_like(valid1).unsqueeze(-1)
            policy_loss = policy_loss + get_loss_nerd(
                [logit1],
                [prob1],
                [q_v1],
                valid1,
                player_ids1,
                legal_actions1,
                [is_correction1],
                clip=self.max_advantage,
                threshold=self.beta,
            )

        if obs2.numel() > 0:
            prob2, pred_v2, _, logit2 = self.net(obs2)
            value_loss = value_loss + F.mse_loss(pred_v2, v2)
            valid2 = torch.ones(prob2.size(0), device=self.device)
            player_ids2 = torch.zeros_like(valid2)
            legal_actions2 = torch.ones_like(prob2)
            is_correction2 = torch.ones_like(valid2).unsqueeze(-1)
            policy_loss = policy_loss + get_loss_nerd(
                [logit2],
                [prob2],
                [q_v2],
                valid2,
                player_ids2,
                legal_actions2,
                [is_correction2],
                clip=self.max_advantage,
                threshold=self.beta,
            )

        # 全体のloss
        loss = value_loss + policy_loss

        # 最適化ステップ
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_value_(self.net.parameters(), self.max_grad_value)
        self.optimizer.step()

        # Target networkの更新
        with torch.no_grad():
            for param, param_target in zip(
                self.net.parameters(), self.target_net.parameters()
            ):
                param_target.data = (
                    self.tau * param.data + (1 - self.tau) * param_target.data
                )

    def get_training_state(self) -> TrainingState:
        """学習状態を取得（チェックポイント保存用）"""
        return {
            "net": self.net.state_dict(),
            "target_net": self.target_net.state_dict(),
            "reg_net": self.reg_net.state_dict(),
            "reg_net_old": self.reg_net_old.state_dict(),
            "optimizer": self.optimizer.state_dict(),
        }

    def load_training_state(self, state: TrainingState) -> None:
        """学習状態を復元（チェックポイント再開用）"""
        self.net.load_state_dict(state["net"])
        self.target_net.load_state_dict(state["target_net"])
        self.reg_net.load_state_dict(state["reg_net"])
        self.reg_net_old.load_state_dict(state["reg_net_old"])
        self.optimizer.load_state_dict(state["optimizer"])
