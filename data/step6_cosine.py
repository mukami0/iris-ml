"""
Step 6: コサイン類似度を自分で計算する
実行: python data/step6_cosine.py
"""
import numpy as np
from sklearn.datasets import load_iris
from sklearn.metrics.pairwise import cosine_similarity

# --- 1. コサイン類似度を手計算で理解する ---
print("=" * 50)
print("【コサイン類似度を手計算】")

def cosine_sim(a, b):
    # 公式: cos(θ) = (a・b) / (|a| × |b|)
    dot   = np.dot(a, b)          # 内積（向きの一致度）
    norm_a = np.linalg.norm(a)    # aの長さ
    norm_b = np.linalg.norm(b)    # bの長さ
    return dot / (norm_a * norm_b)

a = np.array([1.0, 2.0, 3.0])
b = np.array([2.0, 4.0, 6.0])   # aの2倍（同じ向き）
c = np.array([3.0, 0.0, 0.0])   # 全く別の向き

print(f"a = {a}")
print(f"b = {b}  (aの2倍)")
print(f"c = {c}  (別の向き)")
print()
print(f"cosine(a, b) = {cosine_sim(a, b):.4f}  ← 向きが同じ → 1.0")
print(f"cosine(a, c) = {cosine_sim(a, c):.4f}  ← 向きが違う → 0に近い")

# --- 2. Irisデータで「最も似たサンプル」を検索する ---
print("\n" + "=" * 50)
print("【Irisデータで類似検索（RAGのretrieveと同じ仕組み）】")

iris = load_iris()
X = iris.data  # 150件 × 4特徴量

# クエリ: 1件目のデータ（setosa）
query = X[0:1]
print(f"\nクエリ（setosa）: {query[0]}")

# 全150件とのコサイン類似度を計算
sims = cosine_similarity(query, X)[0]  # shape: (150,)

# 上位5件を取得（自分自身を除く）
top5_idx = np.argsort(sims)[::-1][1:6]

print(f"\n{'順位':<4} {'類似度':>6}  {'特徴量':<35} {'種類'}")
print("-" * 65)
for rank, idx in enumerate(top5_idx, 1):
    species = iris.target_names[iris.target[idx]]
    print(f"{rank:<4} {sims[idx]:.4f}  {str(X[idx]):<35} {species}")
