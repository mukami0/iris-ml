"""
Step 5: 複数アルゴリズムを比較する
実行: python data/step5_compare.py
"""
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

iris = load_iris()
X, y = iris.data, iris.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

models = {
    "決定木":             DecisionTreeClassifier(max_depth=3, random_state=42),
    "k-NN":               KNeighborsClassifier(n_neighbors=5),
    "ロジスティック回帰": LogisticRegression(max_iter=200),
    "ランダムフォレスト": RandomForestClassifier(n_estimators=100, random_state=42),
}

print(f"{'アルゴリズム':<18} {'学習精度':>8} {'テスト精度':>10}")
print("-" * 40)

for name, model in models.items():
    model.fit(X_train, y_train)
    train_acc = accuracy_score(y_train, model.predict(X_train))
    test_acc  = accuracy_score(y_test,  model.predict(X_test))
    print(f"{name:<18} {train_acc:>8.1%} {test_acc:>10.1%}")
