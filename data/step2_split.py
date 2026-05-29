"""
Step 2: データを準備する（学習用・テスト用に分割）
実行: python data/step2_split.py
"""
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
import pandas as pd

iris = load_iris()
X = iris.data    # 特徴量（花びら・がく片のサイズ）
y = iris.target  # 正解ラベル（0=setosa, 1=versicolor, 2=virginica）

# 8割を学習用、2割をテスト用に分割
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,    # テスト用: 20%
    random_state=42,  # 毎回同じ結果になるよう固定
    stratify=y,       # 各種類が均等に分割されるよう調整
)

print("=" * 50)
print("【分割結果】")
print(f"学習データ: {X_train.shape[0]} 件")
print(f"テストデータ: {X_test.shape[0]} 件")

print("\n【テストデータの種類ごとの件数】")
df_test = pd.DataFrame({"species": [iris.target_names[t] for t in y_test]})
print(df_test["species"].value_counts())

print("\n【特徴量の形】")
print(f"X_train: {X_train.shape}  → (行数, 特徴量の数)")
print(f"y_train: {y_train.shape}  → (行数,)")
