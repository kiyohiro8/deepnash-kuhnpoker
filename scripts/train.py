"""Kuhn PokerでのDeepNash学習スクリプト"""
from __future__ import annotations

import argparse
import json
import random
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

import matplotlib
import numpy as np
import torch
from tqdm import tqdm

# srcからのインポート
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.agents import DeepNashAgent, OptimalAgent, RandomAgent
from src.kuhn_poker import KuhnPoker
from src.training import (
    collect_trajectories,
    evaluate,
    save_checkpoint,
    load_checkpoint,
    format_seconds,
    summarize_timing,
    install_learn_profiler,
)


def set_seed(seed: int) -> None:
    """乱数シードを設定"""
    random.seed(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)


def plot_history(history: dict, output_path: Path) -> None:
    """学習曲線をプロット"""
    import matplotlib.pyplot as plt

    iters = np.array(history["iteration"])

    def plot_eval(ax, evals, title):
        mean_1 = np.array([e["mean_1"] for e in evals])
        std_1 = np.array([e["std_1"] for e in evals])
        mean_2 = np.array([e["mean_2"] for e in evals])
        std_2 = np.array([e["std_2"] for e in evals])

        ax.plot(iters, mean_1, label="player1")
        ax.fill_between(iters, mean_1 - std_1, mean_1 + std_1, alpha=0.2)
        ax.plot(iters, mean_2, label="player2")
        ax.fill_between(iters, mean_2 - std_2, mean_2 + std_2, alpha=0.2)
        ax.set_title(title)
        ax.set_xlabel("iteration")
        ax.set_ylabel("mean return")
        ax.grid(True)
        ax.legend()

    panels = []
    if history.get("random"):
        panels.append(("random", "vs RandomAgent"))
    if history.get("optimal"):
        panels.append(("optimal", "vs OptimalAgent"))
    if not panels:
        raise ValueError("No evaluation data to plot.")

    fig, axes = plt.subplots(1, len(panels), figsize=(6 * len(panels), 4), sharey=True)
    if len(panels) == 1:
        axes = [axes]
    for ax, (key, title) in zip(axes, panels):
        plot_eval(ax, history[key], title)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Train DeepNash on Kuhn Poker and plot evaluation curves."
    )
    parser.add_argument("--num-iterations", type=int, default=200)
    parser.add_argument("--eval-interval", type=int, default=20)
    parser.add_argument("--eval-trials", type=int, default=5)
    parser.add_argument("--eval-episodes", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("result/deepnash_kuhnpoker")
    )
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--delta-m", type=int, default=None)
    parser.add_argument(
        "--skip-random", action="store_true", help="Skip evaluation vs RandomAgent."
    )
    parser.add_argument(
        "--collect-workers",
        type=int,
        default=1,
        help="Parallel workers for trajectory collection.",
    )
    parser.add_argument(
        "--vectorized-envs",
        type=int,
        default=1,
        help="Environments per collector process.",
    )
    parser.add_argument(
        "--save-checkpoint",
        action="store_true",
        default=True,
        help="Save model checkpoint (.pth). Use --no-save-checkpoint to skip.",
    )
    parser.add_argument(
        "--no-save-checkpoint",
        action="store_false",
        dest="save_checkpoint",
        help="Disable saving model checkpoint.",
    )
    parser.add_argument(
        "--checkpoint-name", type=str, default=None, help="Optional checkpoint filename."
    )
    parser.add_argument(
        "--resume", type=Path, default=None, help="Resume training from checkpoint file."
    )
    parser.add_argument(
        "--profile",
        action="store_true",
        help="Print timing breakdown for collect/learn/eval.",
    )
    parser.add_argument(
        "--profile-learn",
        action="store_true",
        help="Break down learn into vtrace/update.",
    )
    args = parser.parse_args()

    matplotlib.use("Agg")
    set_seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    env = KuhnPoker()
    agent = DeepNashAgent()
    if args.batch_size is not None:
        agent.batch_size = args.batch_size
    if args.delta_m is not None:
        agent.delta_m = args.delta_m
    random_agent = RandomAgent()
    optimal_agent = OptimalAgent()

    if args.collect_workers < 1 or args.vectorized_envs < 1:
        raise ValueError("collect-workers and vectorized-envs must be >= 1.")
    if args.collect_workers > 1:
        print(
            f"trajectory collection: workers={args.collect_workers}, "
            f"envs/worker={args.vectorized_envs}"
        )
    elif args.vectorized_envs > 1:
        print(f"trajectory collection: vectorized envs={args.vectorized_envs}")

    timing: dict[str, list[float]] = {
        "collect": [],
        "learn": [],
        "eval": [],
        "calc_vtrace": [],
        "update": [],
    }
    overall_start = time.perf_counter()
    checkpoint_paths: list[Path] = []
    last_checkpoint_iter: int | None = None

    # チェックポイントからの再開または新規開始
    if args.resume is not None:
        if not args.resume.exists():
            print(f"Error: checkpoint not found: {args.resume}")
            return 1
        print(f"Resuming from checkpoint: {args.resume}")
        start_iteration, history = load_checkpoint(agent, args.resume)
        print(f"Resumed at iteration {start_iteration}")
    else:
        start_iteration = 0
        history: dict = {"iteration": [], "random": [], "optimal": []}

        eval_start = time.perf_counter()
        random_eval, optimal_eval = evaluate(
            agent,
            random_agent,
            optimal_agent,
            eval_trials=args.eval_trials,
            eval_episodes=args.eval_episodes,
            skip_random=args.skip_random,
        )
        if args.profile:
            timing["eval"].append(time.perf_counter() - eval_start)
        history["iteration"].append(0)
        if random_eval is not None:
            history["random"].append(random_eval)
        if optimal_eval is not None:
            history["optimal"].append(optimal_eval)
        if random_eval is None:
            print("iter 0", optimal_eval)
        else:
            print("iter 0", random_eval, optimal_eval)
        if args.save_checkpoint:
            checkpoint_paths.append(
                save_checkpoint(
                    agent,
                    history,
                    args.output_dir,
                    iteration=0,
                    checkpoint_name=args.checkpoint_name,
                    num_iterations=args.num_iterations,
                    eval_interval=args.eval_interval,
                    eval_trials=args.eval_trials,
                    eval_episodes=args.eval_episodes,
                    seed=args.seed,
                    skip_random=args.skip_random,
                    collect_workers=args.collect_workers,
                    vectorized_envs=args.vectorized_envs,
                )
            )
            last_checkpoint_iter = 0

    executor = None
    if args.collect_workers > 1:
        executor = ProcessPoolExecutor(max_workers=args.collect_workers)

    try:
        if args.profile_learn:
            install_learn_profiler(agent, timing)
        for i in tqdm(range(start_iteration + 1, args.num_iterations + 1)):
            collect_start = time.perf_counter()
            trajectories = collect_trajectories(
                agent,
                env,
                agent.batch_size,
                args.vectorized_envs,
                args.collect_workers,
                args.seed,
                i,
                executor,
            )
            collect_time = time.perf_counter() - collect_start
            learn_start = time.perf_counter()
            agent.learn(trajectories)
            learn_time = time.perf_counter() - learn_start
            if args.profile:
                timing["collect"].append(collect_time)
                timing["learn"].append(learn_time)

            if i % args.eval_interval == 0:
                eval_start = time.perf_counter()
                random_eval, optimal_eval = evaluate(
                    agent,
                    random_agent,
                    optimal_agent,
                    eval_trials=args.eval_trials,
                    eval_episodes=args.eval_episodes,
                    skip_random=args.skip_random,
                )
                if args.profile:
                    timing["eval"].append(time.perf_counter() - eval_start)
                history["iteration"].append(i)
                if random_eval is not None:
                    history["random"].append(random_eval)
                if optimal_eval is not None:
                    history["optimal"].append(optimal_eval)
                if random_eval is None:
                    print(f"iter {i}", optimal_eval)
                else:
                    print(f"iter {i}", random_eval, optimal_eval)
                if args.save_checkpoint:
                    checkpoint_paths.append(
                        save_checkpoint(
                            agent,
                            history,
                            args.output_dir,
                            iteration=i,
                            checkpoint_name=args.checkpoint_name,
                            num_iterations=args.num_iterations,
                            eval_interval=args.eval_interval,
                            eval_trials=args.eval_trials,
                            eval_episodes=args.eval_episodes,
                            seed=args.seed,
                            skip_random=args.skip_random,
                            collect_workers=args.collect_workers,
                            vectorized_envs=args.vectorized_envs,
                        )
                    )
                    last_checkpoint_iter = i
    finally:
        if executor is not None:
            executor.shutdown()

    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    history_path = args.output_dir / f"history_{timestamp}.json"
    plot_path = args.output_dir / f"learning_curve_{timestamp}.png"

    history_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
    plot_history(history, plot_path)
    if args.save_checkpoint and last_checkpoint_iter != args.num_iterations:
        checkpoint_paths.append(
            save_checkpoint(
                agent,
                history,
                args.output_dir,
                iteration=args.num_iterations,
                checkpoint_name=args.checkpoint_name,
                num_iterations=args.num_iterations,
                eval_interval=args.eval_interval,
                eval_trials=args.eval_trials,
                eval_episodes=args.eval_episodes,
                seed=args.seed,
                skip_random=args.skip_random,
                collect_workers=args.collect_workers,
                vectorized_envs=args.vectorized_envs,
            )
        )
    if not checkpoint_paths:
        print(f"saved {history_path} and {plot_path}")
    else:
        latest_checkpoint = checkpoint_paths[-1]
        print(
            f"saved {history_path}, {plot_path}, and {len(checkpoint_paths)} checkpoint(s). "
            f"Latest: {latest_checkpoint}"
        )
    if args.profile:
        total_time = time.perf_counter() - overall_start
        print("timing summary:")
        print(summarize_timing("collect", timing["collect"]))
        print(summarize_timing("learn", timing["learn"]))
        print(summarize_timing("eval", timing["eval"]))
        if args.profile_learn:
            print(summarize_timing("calc_vtrace", timing["calc_vtrace"]))
            print(summarize_timing("update", timing["update"]))
        print(f"total: {format_seconds(total_time)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
