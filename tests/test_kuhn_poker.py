import sys
from pathlib import Path

import pytest
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))
from src.kuhn_poker import KuhnPoker


def test_kuhn_poker():
    # Test 1: Player bets, opponent folds
    game = KuhnPoker(debug_cards=[2, 1])  # Player has a higher card
    _, _, done = game.step(0)  # Player bets
    assert done == False
    _, _, done = game.step(3)  # Opponent folds
    assert done == True

    # Test 2: Player checks, opponent bets, player calls
    game = KuhnPoker(debug_cards=[2, 1])  # Player has a higher card
    _, _, done = game.step(1)  # Player checks
    assert done == False
    _, _, done = game.step(0)  # Opponent bets
    assert done == False
    _, _, done = game.step(2)  # Player calls
    assert done == True

    # Test 3: Player checks, opponent checks
    game = KuhnPoker(debug_cards=[1, 2])  # Opponent has a higher card
    _, _, done = game.step(1)  # Player checks
    assert done == False
    _, _, done = game.step(1)  # Opponent checks
    assert done == True

    # Test 4: Player bets, opponent calls
    game = KuhnPoker(debug_cards=[1, 2])  # Opponent has a higher card
    _, _, done = game.step(0)  # Player bets
    assert done == False
    _, _, done = game.step(2)  # Opponent calls
    assert done == True

    # Test 5: Player checks, opponent bets, player folds
    game = KuhnPoker(debug_cards=[1, 2])  # Opponent has a higher card
    _, _, done = game.step(1)  # Player checks
    assert done == False
    _, _, done = game.step(0)  # Opponent bets
    assert done == False
    _, _, done = game.step(3)  # Player folds
    assert done == True


def test_kuhn_poker_rewards():
    # Test 1: Player bets, opponent folds
    # Expected: Player wins 1 (opponent's pot)
    game = KuhnPoker(debug_cards=[2, 1])  # Player has a higher card
    _, _, done = game.step(0)  # Player bets
    assert done == False
    reward_player, reward_opponent, done = game.step(3)  # Opponent folds
    assert done == True
    assert reward_player == 1
    assert reward_opponent == -1

    # Test 2: Player checks, opponent bets, player calls
    # Expected: Player wins 2 (player's bet and opponent's bet)
    game = KuhnPoker(debug_cards=[2, 1])  # Player has a higher card
    _, _, done = game.step(1)  # Player checks
    assert done == False
    _, _, done = game.step(0)  # Opponent bets
    assert done == False
    reward_player, reward_opponent, done = game.step(2)  # Player calls
    assert done == True
    assert reward_player == 2
    assert reward_opponent == -2

    # Test 3: Player checks, opponent checks
    # Expected: Opponent wins 1 (player's pot)
    game = KuhnPoker(debug_cards=[1, 2])  # Opponent has a higher card
    _, _, done = game.step(1)  # Player checks
    assert done == False
    reward_player, reward_opponent, done = game.step(1)  # Opponent checks
    assert done == True
    assert reward_player == -1
    assert reward_opponent == 1

    # Test 4: Player bets, opponent calls
    # Expected: Opponent wins 2 (player's bet and opponent's pot)
    game = KuhnPoker(debug_cards=[1, 2])  # Opponent has a higher card
    _, _, done = game.step(0)  # Player bets
    assert done == False
    reward_player, reward_opponent, done = game.step(2)  # Opponent calls
    assert done == True
    assert reward_player == -2
    assert reward_opponent == 2

    # Test 5: Player checks, opponent bets, player folds
    # Expected: Opponent wins 1 (player's pot)
    game = KuhnPoker(debug_cards=[1, 2])  # Opponent has a higher card
    _, _, done = game.step(1)  # Player checks
    assert done == False
    _, _, done = game.step(0)  # Opponent bets
    assert done == False
    reward_player, reward_opponent, done = game.step(3)  # Player folds
    assert done == True
    assert reward_player == -1
    assert reward_opponent == 1

    # Test 6: Player checks, opponent bets, player calls
    # Expected: Player wins 1 (player's pot)
    game = KuhnPoker(debug_cards=[2, 1])  # player has a higher card
    _, _, done = game.step(1)  # Player checks
    assert done == False
    _, _, done = game.step(0)  # Opponent bets
    assert done == False
    reward_player, reward_opponent, done = game.step(2)  # Player callss
    assert done == True
    assert reward_player == 2
    assert reward_opponent == -2


def test_kuhn_poker_5cards():
    # Test 1: Player bets, opponent folds
    game = KuhnPoker(num_cards=5, debug_cards=[2, 1])  # Player has a higher card
    _, _, done = game.step(0)  # Player bets
    assert done == False
    _, _, done = game.step(3)  # Opponent folds
    assert done == True

    # Test 2: Player checks, opponent bets, player calls
    game = KuhnPoker(num_cards=5, debug_cards=[2, 1])  # Player has a higher card
    _, _, done = game.step(1)  # Player checks
    assert done == False
    _, _, done = game.step(0)  # Opponent bets
    assert done == False
    _, _, done = game.step(2)  # Player calls
    assert done == True

    # Test 3: Player checks, opponent checks
    game = KuhnPoker(num_cards=5, debug_cards=[1, 2])  # Opponent has a higher card
    _, _, done = game.step(1)  # Player checks
    assert done == False
    _, _, done = game.step(1)  # Opponent checks
    assert done == True

    # Test 4: Player bets, opponent calls
    game = KuhnPoker(num_cards=5, debug_cards=[1, 2])  # Opponent has a higher card
    _, _, done = game.step(0)  # Player bets
    assert done == False
    _, _, done = game.step(2)  # Opponent calls
    assert done == True

    # Test 5: Player checks, opponent bets, player folds
    game = KuhnPoker(num_cards=5, debug_cards=[1, 2])  # Opponent has a higher card
    _, _, done = game.step(1)  # Player checks
    assert done == False
    _, _, done = game.step(0)  # Opponent bets
    assert done == False
    _, _, done = game.step(3)  # Player folds
    assert done == True


def test_kuhn_poker_rewards_5cards():
    # Test 1: Player bets, opponent folds
    # Expected: Player wins 1 (opponent's pot)
    game = KuhnPoker(num_cards=5, debug_cards=[2, 1])  # Player has a higher card
    _, _, done = game.step(0)  # Player bets
    assert done == False
    reward_player, reward_opponent, done = game.step(3)  # Opponent folds
    assert done == True
    assert reward_player == 1
    assert reward_opponent == -1

    # Test 2: Player checks, opponent bets, player calls
    # Expected: Player wins 2 (player's bet and opponent's bet)
    game = KuhnPoker(num_cards=5, debug_cards=[2, 1])  # Player has a higher card
    _, _, done = game.step(1)  # Player checks
    assert done == False
    _, _, done = game.step(0)  # Opponent bets
    assert done == False
    reward_player, reward_opponent, done = game.step(2)  # Player calls
    assert done == True
    assert reward_player == 2
    assert reward_opponent == -2

    # Test 3: Player checks, opponent checks
    # Expected: Opponent wins 1 (player's pot)
    game = KuhnPoker(num_cards=5, debug_cards=[1, 2])  # Opponent has a higher card
    _, _, done = game.step(1)  # Player checks
    assert done == False
    reward_player, reward_opponent, done = game.step(1)  # Opponent checks
    assert done == True
    assert reward_player == -1
    assert reward_opponent == 1

    # Test 4: Player bets, opponent calls
    # Expected: Opponent wins 2 (player's bet and opponent's pot)
    game = KuhnPoker(num_cards=5, debug_cards=[1, 2])  # Opponent has a higher card
    _, _, done = game.step(0)  # Player bets
    assert done == False
    reward_player, reward_opponent, done = game.step(2)  # Opponent calls
    assert done == True
    assert reward_player == -2
    assert reward_opponent == 2

    # Test 5: Player checks, opponent bets, player folds
    # Expected: Opponent wins 1 (player's pot)
    game = KuhnPoker(num_cards=5, debug_cards=[1, 2])  # Opponent has a higher card
    _, _, done = game.step(1)  # Player checks
    assert done == False
    _, _, done = game.step(0)  # Opponent bets
    assert done == False
    reward_player, reward_opponent, done = game.step(3)  # Player folds
    assert done == True
    assert reward_player == -1
    assert reward_opponent == 1

    game = KuhnPoker(num_cards=5, debug_cards=[1, 2])
    assert game.get_observe()["observe"].shape == (9,)
