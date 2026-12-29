import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import train_test_split

rng = np.random.default_rng(42)
n = 2000
X = pd.DataFrame({
    "amount": rng.exponential(scale=120, size=n),
    "hour": rng.integers(0, 24, size=n),
    "v1": rng.normal(0, 1, size=n),
    "v2": rng.normal(0, 1, size=n),
})
risk = 0.015 * X["amount"] - 1.4 * X["v1"] + (X["hour"] < 5) * 1.2 - 5.5
y = (rng.random(n) < 1 / (1 + np.exp(-risk))).astype(int)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

model = LogisticRegression(class_weight="balanced", max_iter=1000)
model.fit(X_train, y_train)

probs = model.predict_proba(X_test)[:, 1]
preds = (probs >= 0.5).astype(int)

print(f"Fraud rate: {y.mean():.2%}")
print(f"ROC-AUC: {roc_auc_score(y_test, probs):.4f}")
print(classification_report(y_test, preds, digits=3))
