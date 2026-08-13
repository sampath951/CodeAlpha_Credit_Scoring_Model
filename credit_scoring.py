import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, classification_report

np.random.seed(42)
n = 1500
df = pd.DataFrame({
    "income": np.random.randint(18000, 180000, n),
    "debt": np.random.randint(1000, 90000, n),
    "payment_history": np.random.randint(50, 101, n),
    "credit_utilization": np.random.uniform(0.05, 0.95, n),
    "credit_age_years": np.random.randint(1, 25, n),
    "late_payments": np.random.poisson(2, n),
    "existing_loans": np.random.randint(0, 6, n)
})
score = (
    0.00002 * df["income"]
    - 0.000025 * df["debt"]
    + 0.045 * df["payment_history"]
    - 2.8 * df["credit_utilization"]
    + 0.12 * df["credit_age_years"]
    - 0.45 * df["late_payments"]
    - 0.35 * df["existing_loans"]
    + np.random.normal(0, 1.2, n)
)
df["creditworthy"] = (score > score.median()).astype(int)
df.to_csv("credit_scoring_dataset.csv", index=False)

X = df.drop(columns="creditworthy")
y = df["creditworthy"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

models = {
    "Logistic Regression": Pipeline([("scaler", StandardScaler()), ("model", LogisticRegression(max_iter=2000))]),
    "Decision Tree": DecisionTreeClassifier(max_depth=6, random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42)
}

results = []
for name, model in models.items():
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    prob = model.predict_proba(X_test)[:, 1]
    results.append({
        "Model": name,
        "Accuracy": accuracy_score(y_test, pred),
        "Precision": precision_score(y_test, pred),
        "Recall": recall_score(y_test, pred),
        "F1": f1_score(y_test, pred),
        "ROC_AUC": roc_auc_score(y_test, prob)
    })
    print("\n", name)
    print(classification_report(y_test, pred))

results_df = pd.DataFrame(results)
results_df.to_csv("model_results.csv", index=False)
print(results_df.round(4))

ax = results_df.set_index("Model")[["Accuracy","Precision","Recall","F1","ROC_AUC"]].plot(kind="bar", figsize=(10,6))
ax.set_ylim(0,1)
ax.set_ylabel("Score")
ax.set_title("Credit Scoring Model Comparison")
plt.tight_layout()
plt.savefig("model_comparison.png", dpi=200)
plt.show()
