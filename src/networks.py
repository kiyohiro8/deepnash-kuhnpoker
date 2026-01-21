"""ニューラルネットワーク定義モジュール"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class Net(nn.Module):
    """Kuhn Poker用のニューラルネットワーク

    Args:
        num_cards: カード枚数（デフォルト: 3）
    """

    def __init__(self, num_cards: int = 3) -> None:
        super(Net, self).__init__()
        self.num_cards = num_cards
        h_dim = 8
        self.feature_extractor_cards = nn.Sequential(
            nn.Linear(num_cards, h_dim),
            nn.ReLU(),
        )
        self.feature_extractor_board = nn.Sequential(
            nn.Linear(4, h_dim),
            nn.ReLU(),
        )
        self.feature_extractor = nn.Sequential(
            nn.Linear(2 * h_dim, h_dim),
            nn.ReLU(),
        )
        self.policy_head = nn.Sequential(
            nn.Linear(h_dim, 2),
        )
        self.value_head = nn.Sequential(
            nn.Linear(h_dim, 1),
        )

    def forward(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """順伝播

        Args:
            x: 入力テンソル (batch_size, num_cards + 4)

        Returns:
            prob: 行動確率 (batch_size, 2)
            value: 状態価値 (batch_size, 1)
            log_prob: 対数行動確率 (batch_size, 2)
            logit: ロジット (batch_size, 2)
        """
        feat_cards = self.feature_extractor_cards(x[:, : self.num_cards])
        feat_board = self.feature_extractor_board(x[:, self.num_cards :])
        feat = torch.cat([feat_cards, feat_board], dim=1)
        feat = self.feature_extractor(feat)
        logit = self.policy_head(feat)
        prob = F.softmax(logit, dim=1)
        log_prob = F.log_softmax(logit, dim=1)
        value = self.value_head(feat)
        return prob, value, log_prob, logit
