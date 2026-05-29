"""
Step 4: モデルを評価する
実行: python data/step4_evaluate.py
"""
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report

iris = load_iris()
X, y = iris.data, iris.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# max_depth=3 vs max_depth=100 で比較
for depth in [3, 100]:
    model = DecisionTreeClassifier(max_depth=depth, random_state=42)
    model.fit(X_train, y_train)

    train_acc = accuracy_score(y_train, model.predict(X_train))
    test_acc  = accuracy_score(y_test,  model.predict(X_test))

    print(f"max_depth={depth}  学習:{train_acc:.1%}  テスト:{test_acc:.1%}")

# depth=3 で詳細レポートを表示
print("\n" + "=" * 50)
print("【depth=3 の詳細レポート】")
model3 = DecisionTreeClassifier(max_depth=3, random_state=42)
model3.fit(X_train, y_train)
y_pred = model3.predict(X_test)

print(classification_report(y_test, y_pred, target_names=iris.target_names))
