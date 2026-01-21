"""学習済みモデルの政策を表示するスクリプト"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent.parent))
from src.agents import Net


def main() -> int:
    parser = argparse.ArgumentParser(description="Print action distributions for a Kuhn Poker checkpoint.")
    parser.add_argument("checkpoint", type=Path, help="Path to checkpoint (.pth).")
    args = parser.parse_args()

    obj = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    if not isinstance(obj, dict) or "weights" not in obj:
        raise ValueError("Checkpoint must be a dict with a 'weights' entry.")

    net = Net(num_cards=3)
    net.load_state_dict(obj["weights"])
    net.eval()

    state_names = {
        0: "state0 (P1 start: bet/check)",
        1: "state1 (P2 after check: bet/check)",
        2: "state2 (P2 after bet: call/fold)",
        3: "state3 (P1 after check->bet: call/fold)",
    }
    card_names = {0: "card0", 1: "card1", 2: "card2"}

    print(f"checkpoint {args.checkpoint}")
    for state in [0, 1, 2, 3]:
        print(f"\n{state_names[state]}")
        for card in [0, 1, 2]:
            card_vec = np.zeros(3, dtype=np.float32)
            card_vec[card] = 1.0
            state_vec = np.zeros(4, dtype=np.float32)
            state_vec[state] = 1.0
            obs = np.concatenate([card_vec, state_vec])[None, :]
            with torch.no_grad():
                prob, _, _, _ = net(torch.tensor(obs))
            p0 = float(prob[0, 0].item())
            p1 = float(prob[0, 1].item())
            if state in (0, 1):
                print(f"  {card_names[card]}: bet {p0:.3f}, check {p1:.3f}")
            else:
                print(f"  {card_names[card]}: call {p0:.3f}, fold {p1:.3f}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
