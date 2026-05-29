"""
Step 7: PCAで4次元→2次元に圧縮して可視化
実行: python data/step7_pca.py
"""
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams['font.family'] = 'Hiragino Sans'

from sklearn.datasets import load_iris
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

iris = load_iris()
X, y = iris.data, iris.target

# --- 1. 標準化（特徴量のスケールを揃える）---
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# --- 2. PCAで2次元に圧縮 ---
pca = PCA(n_components=2)
X_2d = pca.fit_transform(X_scaled)

print("=" * 50)
print("【PCAの情報保持率】")
for i, ratio in enumerate(pca.explained_variance_ratio_, 1):
    print(f"  第{i}主成分: {ratio:.1%}")
print(f"  合計: {sum(pca.explained_variance_ratio_):.1%} の情報を保持")

# --- 3. 可視化 ---
colors = ["#e74c3c", "#2ecc71", "#3498db"]
markers = ["o", "s", "^"]

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# 左: PCA後の2次元散布図
ax = axes[0]
for i, (name, color, marker) in enumerate(zip(iris.target_names, colors, markers)):
    mask = y == i
    ax.scatter(X_2d[mask, 0], X_2d[mask, 1],
               c=color, marker=marker, label=name, alpha=0.8, s=60)
ax.set_xlabel("第1主成分")
ax.set_ylabel("第2主成分")
ax.set_title("PCA — 4次元 → 2次元（類似するものが近くに集まる）")
ax.legend()
ax.grid(True, alpha=0.3)

# 右: 元の特徴量2つで散布図（比較用）
ax = axes[1]
for i, (name, color, marker) in enumerate(zip(iris.target_names, colors, markers)):
    mask = y == i
    ax.scatter(X[mask, 2], X[mask, 3],
               c=color, marker=marker, label=name, alpha=0.8, s=60)
ax.set_xlabel("petal length (cm)")
ax.set_ylabel("petal width (cm)")
ax.set_title("元の特徴量（花びらの長さ・幅）")
ax.legend()
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("data/step7_pca.png", dpi=150, bbox_inches="tight")
print("\nグラフを保存しました: data/step7_pca.png")
