"""NeuRD (Neural Replicator Dynamics) 損失計算モジュール"""
from __future__ import annotations

from typing import Sequence

import torch


def _apply_force_with_threshold(
    decision_outputs: torch.Tensor,
    force: torch.Tensor,
    threshold: float,
    threshold_center: torch.Tensor,
) -> torch.Tensor:
    """閾値以下の力を適用する"""
    can_decrease = decision_outputs - threshold_center > -threshold
    can_increase = decision_outputs - threshold_center < threshold
    force_negative = torch.clamp(force, max=0.0)
    force_positive = torch.clamp(force, min=0.0)
    clipped_force = can_decrease * force_negative + can_increase * force_positive
    return decision_outputs * clipped_force.detach()


def _renormalize(loss: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """損失を有効ステップ数で正規化する"""
    loss = torch.sum(loss * mask)
    normalization = torch.sum(mask)
    return loss / (normalization + (normalization == 0.0))


def get_loss_nerd(
    logit_list: Sequence[torch.Tensor],
    policy_list: Sequence[torch.Tensor],
    q_vr_list: Sequence[torch.Tensor],
    valid: torch.Tensor,
    player_ids: torch.Tensor,
    legal_actions: torch.Tensor,
    importance_sampling_correction: Sequence[torch.Tensor],
    clip: float = 100,
    threshold: float = 2,
) -> torch.Tensor:
    """NeuRD (Neural Replicator Dynamics) 損失を計算する

    Args:
        logit_list: 各プレイヤーのlogit
        policy_list: 各プレイヤーの方策
        q_vr_list: 各プレイヤーのQ値推定
        valid: 有効なステップのマスク
        player_ids: 各ステップのプレイヤーID
        legal_actions: 合法アクションのマスク
        importance_sampling_correction: 重要度サンプリング補正
        clip: アドバンテージのクリッピング値
        threshold: NeuRDの閾値

    Returns:
        NeuRD損失
    """
    assert isinstance(importance_sampling_correction, list)
    loss_pi_list = []
    for k, (logit_pi, pi, q_vr, is_c) in enumerate(
        zip(logit_list, policy_list, q_vr_list, importance_sampling_correction)
    ):
        assert logit_pi.shape[0] == q_vr.shape[0]
        # loss policy
        adv_pi = q_vr - torch.sum(pi * q_vr, dim=-1, keepdim=True)
        adv_pi = is_c.to(adv_pi.device) * adv_pi  # importance sampling correction
        adv_pi = torch.clip(adv_pi, min=-clip, max=clip)
        adv_pi = adv_pi.detach()

        logits = logit_pi - torch.mean(logit_pi * legal_actions, dim=-1, keepdim=True)

        threshold_center = torch.zeros_like(logits)

        nerd_loss = torch.sum(
            legal_actions
            * _apply_force_with_threshold(logits, adv_pi, threshold, threshold_center),
            axis=-1,
        )
        nerd_loss = -_renormalize(nerd_loss, valid.to(player_ids.device) * (player_ids == k))
        loss_pi_list.append(nerd_loss)
    return sum(loss_pi_list)
