# Iris ML — 機械学習基礎学習

Irisデータセットを使って機械学習の基礎を学ぶプロジェクト。
最終目標はRAG（Retrieval-Augmented Generation）の仕組みの理解。

## 学習ステップ

| Step | 内容 |
|------|------|
| 1 | EDA — データの理解 |
| 2 | データ分割（学習/テスト） |
| 3 | 決定木で学習 |
| 4 | モデルの評価（精度・過学習） |
| 5 | 複数アルゴリズムの比較 |
| 6 | コサイン類似度の実装 |
| 7 | PCAによる可視化 |
| 8 | ミニ検索システム（RAGのretrieveと同構造） |

## 実行環境

- Python 3.9
- scikit-learn / numpy / pandas / matplotlib

## セットアップ

```bash
python -m venv venv
venv/bin/pip install -r requirements.txt
```

## 実行

```bash
python data/step1_eda.py
```
