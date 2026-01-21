"""最適戦略エージェント（3枚カードKuhn Poker用）"""
from __future__ import annotations

import numpy as np

from ..types import Observation


class OptimalAgent:
    """Kuhn Pokerの最適戦略（Nash均衡）に従うエージェント

    3枚カードのKuhn Pokerに対応。
    alpha=0.3でNash均衡戦略を実現。
    """

    def __init__(self, alpha: float = 0.3) -> None:
        """
        Args:
            alpha: ブラフ確率パラメータ（0 < alpha <= 1/3）
        """
        self.alpha = alpha

    def act(self, obs: Observation) -> tuple[int, None]:
        """観測に基づいて最適行動を選択

        Args:
            obs: 観測情報

        Returns:
            (選択した行動, None)
        """
        # 0: bet, 1: check, 2: call, 3: fold
        card = int(np.argmax(obs["observe"][:3]))
        legal_actions = obs["legal_actions"]
        player = obs["player"]

        if player == 2:
            return self._act_player2(card, legal_actions)
        else:
            return self._act_player1(card, legal_actions)

    def _act_player2(self, card: int, legal_actions: list[int]) -> tuple[int, None]:
        """Player 2の行動選択"""
        # ランク0のカードを持っているとき、常にコールせず1/3の確率でベットする
        if card == 0:
            if 3 in legal_actions:
                return 3, None
            elif 0 in legal_actions and np.random.rand() < 1 / 3:
                return 0, None
            else:
                return 1, None
        # ランク1のカードを持っているとき、可能ならチェックし、そうでなければ1/3の確率でコールする
        elif card == 1:
            if 1 in legal_actions:
                return 1, None
            elif 2 in legal_actions and np.random.rand() < 1 / 3:
                return 2, None
            else:
                return 3, None
        # ランク2のカードを持っているとき、常にベットまたはコールする
        elif card == 2:
            if 0 in legal_actions:
                return 0, None
            elif 2 in legal_actions:
                return 2, None
            else:
                raise ValueError("invalid actions")
        else:
            raise ValueError("invalid card")

    def _act_player1(self, card: int, legal_actions: list[int]) -> tuple[int, None]:
        """Player 1の行動選択"""
        # ランク0のカードを持っているとき、alphaの確率でベットする
        if card == 0:
            if 3 in legal_actions:
                return 3, None
            elif 0 in legal_actions and np.random.rand() < self.alpha:
                return 0, None
            else:
                return 1, None
        # ランク1のカードを持っているとき、可能なら常にチェック、相手がベットしているときはalpha+1/3の確率でコールする
        elif card == 1:
            if 1 in legal_actions:
                return 1, None
            elif 2 in legal_actions and np.random.rand() < self.alpha + 1 / 3:
                return 2, None
            else:
                return 3, None
        # ランク2のカードを持っているとき、常にコールし、alpha*3の確率でベットする
        elif card == 2:
            if 2 in legal_actions:
                return 2, None
            elif 0 in legal_actions and np.random.rand() < 3 * self.alpha:
                return 0, None
            else:
                return 1, None
        else:
            raise ValueError("invalid card")
