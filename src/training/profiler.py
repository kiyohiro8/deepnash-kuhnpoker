"""プロファイリングモジュール"""
from __future__ import annotations

import time
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..agents.deepnash_agent import DeepNashAgent


def format_seconds(seconds: float) -> str:
    """秒数を人間が読みやすい形式にフォーマット

    Args:
        seconds: 秒数

    Returns:
        フォーマットされた文字列
    """
    if seconds < 60:
        return f"{seconds:.2f}s"
    minutes = int(seconds // 60)
    remainder = seconds - minutes * 60
    return f"{minutes}m{remainder:05.2f}s"


def summarize_timing(label: str, durations: list[float]) -> str:
    """タイミング情報のサマリーを生成

    Args:
        label: ラベル
        durations: 時間のリスト

    Returns:
        サマリー文字列
    """
    if not durations:
        return f"{label}: n=0"
    total = sum(durations)
    mean = total / len(durations)
    return f"{label}: n={len(durations)} total={format_seconds(total)} avg={format_seconds(mean)}"


def install_learn_profiler(agent: DeepNashAgent, timing: dict[str, list[float]]) -> None:
    """エージェントの学習メソッドにプロファイラーをインストール

    Args:
        agent: エージェント
        timing: タイミング情報を格納する辞書
    """
    original_calc = agent._calc_vtrace
    original_update = agent._update

    def profiled_calc(*args, **kwargs):
        start = time.perf_counter()
        result = original_calc(*args, **kwargs)
        timing["calc_vtrace"].append(time.perf_counter() - start)
        return result

    def profiled_update(*args, **kwargs):
        start = time.perf_counter()
        result = original_update(*args, **kwargs)
        timing["update"].append(time.perf_counter() - start)
        return result

    agent._calc_vtrace = profiled_calc  # type: ignore[assignment]
    agent._update = profiled_update  # type: ignore[assignment]
