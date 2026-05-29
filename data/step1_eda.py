"""
Step 1: データを理解する（EDA: Exploratory Data Analysis）
実行: python data/step1_eda.py
"""
from sklearn.datasets import load_iris
import pandas as pd

# データ読み込み
iris = load_iris()
df = pd.DataFrame(iris.data, columns=iris.feature_names)
df["species"] = [iris.target_names[t] for t in iris.target]

# --- 1. 全体像 ---
print("=" * 50)
print("【データの形】")
print(f"行数: {df.shape[0]}, 列数: {df.shape[1]}")

print("\n【最初の5行】")
print(df.head())

print("\n【列名と型】")
print(df.dtypes)

# --- 2. 種類ごとの件数 ---
print("\n" + "=" * 50)
print("【種類ごとの件数】")
print(df["species"].value_counts())

# --- 3. 基本統計量 ---
print("\n" + "=" * 50)
print("【基本統計量】")
print(df.describe().round(2))

# --- 4. 種類ごとの平均 ---
print("\n" + "=" * 50)
print("【種類ごとの特徴量の平均】")
print(df.groupby("species").mean().round(2))
