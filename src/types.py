"""型定義モジュール"""
from __future__ import annotations

from typing import Any, TypedDict

import numpy as np
import numpy.typing as npt
import torch


class Observation(TypedDict):
    """エージェントが受け取る観測情報"""

    player: int
    time: int
    observe: npt.NDArray[np.float32]
    legal_actions: list[int]


class Timestep(TypedDict):
    """軌跡の1ステップ"""

    player: int
    time: int
    observe: npt.NDArray[np.float32]
    action: int
    action_prob: npt.NDArray[np.float32] | list[float]
    reward: tuple[float, float]
    done: bool


class BatchDict(TypedDict):
    """学習用バッチ"""

    v1: torch.Tensor
    v2: torch.Tensor
    q_v1: torch.Tensor
    q_v2: torch.Tensor
    obs1: torch.Tensor
    obs2: torch.Tensor
    action1: torch.Tensor
    action2: torch.Tensor
    p_i: float


class TrainingState(TypedDict):
    """チェックポイント用の学習状態"""

    net: dict[str, torch.Tensor]
    target_net: dict[str, torch.Tensor]
    reg_net: dict[str, torch.Tensor]
    reg_net_old: dict[str, torch.Tensor]
    optimizer: dict[str, Any]
