"""チェックポイント管理モジュール"""
from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch

if TYPE_CHECKING:
    from ..agents.deepnash_agent import DeepNashAgent


def checkpoint_filename(base_name: str | None, iteration: int) -> str:
    """チェックポイントのファイル名を生成

    Args:
        base_name: ベースファイル名（Noneの場合デフォルト）
        iteration: イテレーション番号

    Returns:
        ファイル名
    """
    base = Path(base_name) if base_name else None
    stem = base.stem if base and base.stem else "deepnash_kuhnpoker"
    suffix = base.suffix if base and base.suffix else ".pth"
    return f"{stem}_iter{iteration}{suffix}"


def save_checkpoint(
    agent: DeepNashAgent,
    history: dict[str, Any],
    output_dir: Path,
    iteration: int,
    checkpoint_name: str | None = None,
    **meta_kwargs: Any,
) -> Path:
    """チェックポイントを保存

    Args:
        agent: エージェント
        history: 学習履歴
        output_dir: 出力ディレクトリ
        iteration: イテレーション番号
        checkpoint_name: チェックポイント名（オプション）
        **meta_kwargs: メタデータに追加する項目

    Returns:
        保存先のパス
    """
    filename = checkpoint_filename(checkpoint_name, iteration)
    checkpoint_path = output_dir / filename
    checkpoint = {
        "weights": agent.net.state_dict(),  # 後方互換性のため残す
        "training_state": agent.get_training_state(),  # 全ネットワーク+optimizer
        "random_evaluations": history.get("random", []),
        "optimal_evaluations": history.get("optimal", []),
        "meta": {
            "iteration": iteration,
            "batch_size": agent.batch_size,
            "delta_m": agent.delta_m,
            **meta_kwargs,
        },
    }
    torch.save(checkpoint, checkpoint_path)
    return checkpoint_path


def load_checkpoint(
    agent: DeepNashAgent, checkpoint_path: Path
) -> tuple[int, dict[str, Any]]:
    """チェックポイントを読み込み、学習状態を復元

    Args:
        agent: エージェント
        checkpoint_path: チェックポイントのパス

    Returns:
        (iteration, history) のタプル
    """
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)

    if "training_state" in checkpoint:
        # 新形式: 全ネットワーク+optimizer
        agent.load_training_state(checkpoint["training_state"])
    elif "weights" in checkpoint:
        # 旧形式: netのみ（他のネットワークも同じ重みで初期化）
        agent.net.load_state_dict(checkpoint["weights"])
        agent.target_net.load_state_dict(checkpoint["weights"])
        agent.reg_net.load_state_dict(checkpoint["weights"])
        agent.reg_net_old.load_state_dict(checkpoint["weights"])
        print("Warning: 旧形式のチェックポイント。target_net/reg_net/optimizerは初期化されました。")
    else:
        raise ValueError("Invalid checkpoint format")

    meta = checkpoint.get("meta", {})
    iteration = meta.get("iteration", 0)
    eval_interval = meta.get("eval_interval", 20)

    history = {
        "iteration": list(range(0, iteration + 1, eval_interval)),
        "random": checkpoint.get("random_evaluations", []),
        "optimal": checkpoint.get("optimal_evaluations", []),
    }
    # iteration 0が含まれているか確認
    if history["iteration"] and history["iteration"][0] != 0:
        history["iteration"] = [0] + history["iteration"]

    return iteration, history
