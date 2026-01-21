import numpy as np

class KuhnPoker:
    def __init__(self, num_cards=3, debug_cards=None):
        self.actions = [0, 1, 2, 3]  # 0: bet, 1: check, 2: call, 3: fold
        assert num_cards >= 2
        self.num_cards = num_cards
        self.cards = np.arange(self.num_cards)
        self.reset(debug_cards)

    def reset(self, debug_cards=None):
        # reset player action
        self.player_action = None
        self.opponent_action = None
        self.player_second_action = None
        # Kuhn pokerの状態は以下の通り
        # 0: no action at first time step
        # 1: check
        # 2: bet
        # 3: check -> bet
        # 4: check -> check
        # 5: bet -> call
        # 6: bet -> fold
        # 7: check -> bet -> call
        # 8: check -> bet -> fold
        # 意思決定時には0~3の4通りの状態しかない
        self.state = 0
        self.time = 0
        # Reset the pots and pay initial amount
        self.player_pot = 1
        self.opponent_pot = 1
        # Randomly assign cards
        cards = self.cards.copy()
        if debug_cards is None:
            np.random.shuffle(cards)
            self.player_card = np.zeros(self.num_cards)
            self.player_card[cards[0]] = 1
            self.opponent_card = np.zeros(self.num_cards)
            self.opponent_card[cards[1]] = 1
        else:
            assert len(debug_cards) == 2
            assert debug_cards[0] in self.cards
            assert debug_cards[1] in self.cards
            assert debug_cards[0] != debug_cards[1]
            self.player_card = np.zeros(self.num_cards)
            self.player_card[debug_cards[0]] = 1
            self.opponent_card = np.zeros(self.num_cards)
            self.opponent_card[debug_cards[1]] = 1

    def step(self, action):
        self.time += 1
        # Update action history and pot if a bet is made
        if self.time == 1:
            self.player_action = action
            if action in [0, 2]:
                self.player_pot += 1
        elif self.time == 2:
            self.opponent_action = action
            if action in [0, 2]:
                self.opponent_pot += 1
        else:
            self.player_second_action = action
            if action in [0, 2]:
                self.player_pot += 1
        self._state_update()

        if self._is_terminal():
            # opponentのfold
            if self.state == 6:
                return self.opponent_pot, -self.opponent_pot, True
            # playerのfold
            elif self.state == 8:
                return -self.player_pot, self.player_pot, True
            # showdown
            else:
                return self._showdown()

        return 0, 0, False

    def get_observe(self):
        if self.time == 0:
            card = self.player_card
        elif self.time == 1:
            card = self.opponent_card
        elif self.time == 2:
            card = self.player_card
        state = np.zeros(4)
        state[self.state] = 1
        if self.time % 2 == 0:
            player = 1
        else:
            player = 2
        observe = {
            "observe": np.concatenate([card, state]),
            "legal_actions": self.get_legal_actions(),
            "time": self.time,
            "player": player
        }
        return observe

    def get_legal_actions(self):
        # action
        # 0: bet, 1: check, 2: call, 3: fold
        # state
        # 0: no action at first time step
        # 1: check
        # 2: bet
        # 3: check -> bet
        # 4: check -> check
        # 5: bet -> call
        # 6: bet -> fold
        # 7: check -> bet -> call
        # 8: check -> bet -> fold
        if self.state == 0:
            return [0, 1]
        elif self.state == 1:
            return [0, 1]
        elif self.state == 2:
            return [2, 3]
        elif self.state == 3:
            return [2, 3]
        else:
            raise ValueError("Invalid state: {} for decision making".format(self.state))

    def _is_terminal(self):
        # ゲーム終了条件は以下の通り
        # 1. timeが3になった場合
        # 2. playerとopponentのどちらかがfoldした場合
        # 3. showdownの場合
        # 1のケース
        if self.time == 3:
            return True
        # 2のケース
        elif self.state in [6, 8]:
            return True
        # 3のケース
        elif self.state in [4, 5, 7]:
            return True
        else:
            return False

    def _showdown(self):
        player_card_value = np.argmax(self.player_card)
        opponent_card_value = np.argmax(self.opponent_card)
        if player_card_value > opponent_card_value:
            return self.opponent_pot, -self.opponent_pot, True # player wins, opponent loses
        else:
            return -self.player_pot, self.player_pot, True # player loses, opponent wins

    def _state_update(self):
        if self.time == 1:
            # check
            if self.player_action == 1:
                self.state = 1
            # bet
            else:
                self.state = 2
        elif self.time == 2:
            if self.state == 1:
                # check -> bet
                if self.opponent_action == 0:
                    self.state = 3
                # check -> check
                elif self.opponent_action == 1:
                    self.state = 4

            else:
                # bet -> call
                if self.opponent_action == 2:
                    self.state = 5
                # bet -> fold
                elif self.opponent_action == 3:
                    self.state = 6
        else:
            # check -> bet -> call
            if self.player_second_action == 2:
                self.state = 7
            # check -> bet -> fold
            elif self.player_second_action == 3:
                self.state = 8
