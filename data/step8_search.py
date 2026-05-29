"""
Step 8: Irisでミニ検索システム — RAGのretrieve()と同じ仕組み
実行: python data/step8_search.py
"""
import numpy as np
from sklearn.datasets import load_iris
from sklearn.metrics.pairwise import cosine_similarity

iris = load_iris()
X = iris.data    # データベース（150件）
y = iris.target  # 正解ラベル

def search(query: np.ndarray, top_k: int = 5) -> list:
    """クエリに最も似たサンプルをtop_k件返す。RAGのretrieve()と同じ構造。"""
    sims = cosine_similarity(query.reshape(1, -1), X)[0]
    top_idx = np.argsort(sims)[::-1][:top_k]
    return [(idx, sims[idx], iris.target_names[y[idx]]) for idx in top_idx]


def show_results(query_label: str, query: np.ndarray):
    print(f"\nクエリ [{query_label}]: {query}")
    print(f"{'順位':<4} {'類似度':>6}  {'種類'}")
    print("-" * 30)
    for rank, (_, sim, species) in enumerate(search(query), 1):
        print(f"{rank:<4} {sim:.4f}  {species}")


print("=" * 50)
print("【ケース1: setosaの典型的なサンプル】")
show_results("setosa", X[0])

print("\n" + "=" * 50)
print("【ケース2: 架空の花（setosaに近いサイズ）】")
show_results("架空の花", np.array([5.0, 3.4, 1.5, 0.2]))

print("\n" + "=" * 50)
print("【ケース3: 架空の花（virginicaに近いサイズ）】")
show_results("架空の花", np.array([6.5, 3.0, 5.5, 2.0]))

print("\n" + "=" * 50)
print("【ケース4: versicolorとvirginicaの中間サイズ】")
show_results("境界付近", np.array([6.0, 2.8, 4.8, 1.5]))
