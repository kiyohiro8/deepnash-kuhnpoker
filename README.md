# DeepNash Kuhn Poker

DeepNashアルゴリズムのKuhn Pokerによる検証実装です。

## 概要

このプロジェクトは、[DeepNash論文](https://arxiv.org/abs/2206.15378)で提案されたアルゴリズムをKuhn Pokerで検証するための実装です。

### DeepNashの主要コンポーネント

- **V-trace**: オフポリシー補正を行う強化学習アルゴリズム
- **NeuRD (Neural Replicator Dynamics)**: ゲーム理論に基づく政策更新
- **正則化報酬変換**: 探索を促進するエントロピー正則化

## ディレクトリ構成

```
deepnash_kuhn/
├── src/                    # コア実装
│   ├── __init__.py
│   ├── kuhn_poker.py      # Kuhn Poker環境
│   ├── agents.py          # DeepNashAgent, OptimalAgent, RandomAgent
│   ├── vtrace.py          # V-trace, NeuRD損失計算
│   └── utils.py           # 評価ユーティリティ
├── scripts/               # 実行スクリプト
│   ├── train_kuhnpoker.py        # 3枚カード版の学習
│   ├── train_kuhnpoker_5cards.py # 5枚カード版の学習
│   └── analyze_policy.py         # 政策分析
├── tests/                 # テスト
│   └── test_kuhn_poker.py
├── pyproject.toml
└── README.md
```

## セットアップ

### 依存関係のインストール

```bash
# uvを使用する場合
uv pip install -e .

# pipを使用する場合
pip install -e .

# 開発用依存関係も含める場合
uv pip install -e ".[dev]"
```

## 使い方

### 学習の実行

```bash
# 標準的なKuhn Poker（3枚カード）での学習
python scripts/train_kuhnpoker.py --num-iterations 200 --output-dir result/

# 5枚カード版での学習
python scripts/train_kuhnpoker_5cards.py --num-iterations 200

# オプション例
python scripts/train_kuhnpoker.py \
    --num-iterations 500 \
    --eval-interval 50 \
    --batch-size 1024 \
    --delta-m 100 \
    --seed 42
```

### チェックポイントからの再開

```bash
python scripts/train_kuhnpoker.py --resume result/deepnash_kuhnpoker_iter100.pth
```

### 学習済みモデルの政策分析

```bash
python scripts/analyze_policy.py result/deepnash_kuhnpoker_iter200.pth
```

## Kuhn Pokerについて

Kuhn Pokerは最小限の不完全情報ゲームで、ゲーム理論アルゴリズムのテストに広く使用されています。

### ルール

1. 各プレイヤーが1枚のカードを受け取る（3枚または5枚のデッキから）
2. 各プレイヤーは1チップをアンティとして出す
3. プレイヤー1が行動：bet（1チップ追加）またはcheck
4. プレイヤー2が行動：
   - プレイヤー1がbetした場合：call（1チップ追加）またはfold
   - プレイヤー1がcheckした場合：bet（1チップ追加）またはcheck
5. プレイヤー2がbetした場合、プレイヤー1はcallまたはfoldを選択

### 最適戦略（3枚カード）

Nash均衡では、プレイヤー1は以下の戦略を取ります：
- カード0（最弱）: α確率でbluff bet
- カード1（中間）: 常にcheck、相手のbetに対して(α+1/3)確率でcall
- カード2（最強）: 3α確率でvalue bet、常にcall

ここでα ∈ [0, 1/3]は任意の値を取れます。

## テスト

```bash
pytest tests/
```

## 参考文献

- [Mastering the Game of Stratego with Model-Free Multiagent Reinforcement Learning](https://arxiv.org/abs/2206.15378)
- [OpenSpiel](https://github.com/google-deepmind/open_spiel) - DeepNashの参考実装を含む
