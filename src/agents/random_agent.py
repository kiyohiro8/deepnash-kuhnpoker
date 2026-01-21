"""ランダムエージェント"""
from __future__ import annotations

import random

from ..types import Observation


class RandomAgent:
    """ランダムに行動を選択するエージェント"""

    def __init__(self) -> None:
        self.num_actions = 2

    def act(self, obs: Observation) -> tuple[int, list[float]]:
        """観測に基づいてランダムな行動を選択

        Args:
            obs: 観測情報

        Returns:
            (選択した行動, 行動確率のリスト)
        """
        return random.choice(obs["legal_actions"]), [1 / self.num_actions] * self.num_actions
