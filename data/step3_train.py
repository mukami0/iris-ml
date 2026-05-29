"""
Step 3: モデルを作る（学習）
実行: python data/step3_train.py
"""
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, export_text

iris = load_iris()
X = iris.data
y = iris.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# モデルを作る
model = DecisionTreeClassifier(max_depth=3, random_state=42)

# 学習させる（X_trainを見てy_trainを予測するルールを自動で作る）
model.fit(X_train, y_train)

print("学習完了！\n")

# モデルが学習したルールを表示
print("=" * 50)
print("【決定木が学んだルール】")
print(export_text(model, feature_names=iris.feature_names))

# 試しに1件予測してみる
sample = X_test[0:1]
predicted = model.predict(sample)
actual = y_test[0]

print("=" * 50)
print("【予測テスト（1件）】")
print(f"特徴量: {sample[0]}")
print(f"予測: {iris.target_names[predicted[0]]}")
print(f"正解: {iris.target_names[actual]}")
