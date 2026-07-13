"""
Customer Churn Prediction
=========================
End-to-end pipeline: synthetic telecom dataset generation (modeled on the
public IBM Telco Customer Churn dataset's structure and known churn drivers),
EDA, classification modeling (Logistic Regression, Random Forest, XGBoost),
and evaluation (accuracy, recall, ROC-AUC).

Note on data: this sandbox has no internet access, so rather than downloading
the real IBM Telco Customer Churn CSV, this script generates a synthetic
dataset with the SAME COLUMNS and the SAME well-documented churn drivers
(month-to-month contracts, low tenure, high monthly charges, no tech
support/security add-ons, electronic-check payment). Swap in the real CSV by
pointing `DATA_PATH` at it -- the rest of the pipeline is unchanged.
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score, recall_score, precision_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix, classification_report
)

try:
    import xgboost as xgb
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

sns.set_theme(style="whitegrid")
OUT = "/mnt/user-data/outputs/churn"
RNG = np.random.default_rng(42)


# ---------------------------------------------------------------------------
# 1. Data generation (stand-in for the real Telco Customer Churn dataset)
# ---------------------------------------------------------------------------
def make_telco_dataset(n=7043, seed=42):
    rng = np.random.default_rng(seed)

    gender = rng.choice(["Male", "Female"], n)
    senior = rng.choice([0, 1], n, p=[0.84, 0.16])
    partner = rng.choice(["Yes", "No"], n, p=[0.48, 0.52])
    dependents = rng.choice(["Yes", "No"], n, p=[0.30, 0.70])

    tenure = rng.integers(0, 73, n)  # months

    contract = rng.choice(
        ["Month-to-month", "One year", "Two year"], n, p=[0.55, 0.21, 0.24]
    )
    paperless = rng.choice(["Yes", "No"], n, p=[0.59, 0.41])
    payment = rng.choice(
        ["Electronic check", "Mailed check", "Bank transfer", "Credit card"],
        n, p=[0.34, 0.23, 0.22, 0.21]
    )

    internet = rng.choice(
        ["Fiber optic", "DSL", "No"], n, p=[0.44, 0.35, 0.21]
    )
    phone = rng.choice(["Yes", "No"], n, p=[0.90, 0.10])
    multiple_lines = np.where(
        phone == "No", "No phone service", rng.choice(["Yes", "No"], n)
    )

    def addon(base_p_yes=0.5):
        return np.where(
            internet == "No", "No internet service",
            rng.choice(["Yes", "No"], n, p=[base_p_yes, 1 - base_p_yes])
        )

    online_security = addon(0.35)
    online_backup = addon(0.40)
    device_protection = addon(0.40)
    tech_support = addon(0.35)
    streaming_tv = addon(0.45)
    streaming_movies = addon(0.45)

    base_charge = np.where(internet == "Fiber optic", 70, np.where(internet == "DSL", 45, 20))
    addon_bonus = (
        (online_security == "Yes").astype(int) * 5
        + (online_backup == "Yes").astype(int) * 5
        + (device_protection == "Yes").astype(int) * 5
        + (tech_support == "Yes").astype(int) * 5
        + (streaming_tv == "Yes").astype(int) * 8
        + (streaming_movies == "Yes").astype(int) * 8
    )
    monthly_charges = np.round(base_charge + addon_bonus + rng.normal(0, 5, n), 2)
    monthly_charges = np.clip(monthly_charges, 18, 120)
    total_charges = np.round(monthly_charges * tenure + rng.normal(0, 20, n), 2)
    total_charges = np.clip(total_charges, 0, None)

    # ---- Churn probability driven by well-known real-world factors ----
    logit = (
        -1.6
        + 1.30 * (contract == "Month-to-month")
        - 1.00 * (contract == "Two year")
        - 0.02 * tenure
        + 0.015 * monthly_charges
        - 0.55 * (tech_support == "Yes")
        - 0.45 * (online_security == "Yes")
        + 0.55 * (payment == "Electronic check")
        + 0.35 * (internet == "Fiber optic")
        - 0.20 * (partner == "Yes")
        - 0.15 * (dependents == "Yes")
        + rng.normal(0, 0.6, n)
    )
    churn_prob = 1 / (1 + np.exp(-logit))
    churn = (rng.random(n) < churn_prob).astype(int)
    churn_label = np.where(churn == 1, "Yes", "No")

    df = pd.DataFrame({
        "customerID": [f"C{100000+i}" for i in range(n)],
        "gender": gender, "SeniorCitizen": senior, "Partner": partner,
        "Dependents": dependents, "tenure": tenure, "PhoneService": phone,
        "MultipleLines": multiple_lines, "InternetService": internet,
        "OnlineSecurity": online_security, "OnlineBackup": online_backup,
        "DeviceProtection": device_protection, "TechSupport": tech_support,
        "StreamingTV": streaming_tv, "StreamingMovies": streaming_movies,
        "Contract": contract, "PaperlessBilling": paperless,
        "PaymentMethod": payment, "MonthlyCharges": monthly_charges,
        "TotalCharges": total_charges, "Churn": churn_label,
    })
    return df


df = make_telco_dataset()
df.to_csv(f"{OUT}/telco_churn_data.csv", index=False)
print(f"Dataset generated: {df.shape[0]} rows, {df.shape[1]} columns")
print(f"Overall churn rate: {(df['Churn']=='Yes').mean():.1%}")


# ---------------------------------------------------------------------------
# 2. Exploratory Data Analysis
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(2, 2, figsize=(13, 10))

# Churn by contract type
churn_by_contract = df.groupby("Contract")["Churn"].apply(lambda s: (s == "Yes").mean()) * 100
churn_by_contract = churn_by_contract.reindex(["Month-to-month", "One year", "Two year"])
axes[0, 0].bar(churn_by_contract.index, churn_by_contract.values, color=["#e74c3c", "#f39c12", "#27ae60"])
axes[0, 0].set_title("Churn Rate by Contract Type")
axes[0, 0].set_ylabel("Churn Rate (%)")
for i, v in enumerate(churn_by_contract.values):
    axes[0, 0].text(i, v + 1, f"{v:.1f}%", ha="center")

# Tenure distribution by churn
sns.histplot(data=df, x="tenure", hue="Churn", bins=30, kde=True, ax=axes[0, 1],
             palette={"Yes": "#e74c3c", "No": "#3498db"}, element="step")
axes[0, 1].set_title("Tenure Distribution by Churn Status")
axes[0, 1].set_xlabel("Tenure (months)")

# Monthly charges by churn
sns.boxplot(data=df, x="Churn", y="MonthlyCharges", ax=axes[1, 0], palette={"Yes": "#e74c3c", "No": "#3498db"})
axes[1, 0].set_title("Monthly Charges by Churn Status")

# Churn by internet service + tech support
pivot = df.groupby(["InternetService", "TechSupport"])["Churn"].apply(lambda s: (s == "Yes").mean() * 100).unstack()
pivot.plot(kind="bar", ax=axes[1, 1])
axes[1, 1].set_title("Churn Rate by Internet Service & Tech Support")
axes[1, 1].set_ylabel("Churn Rate (%)")
axes[1, 1].legend(title="Tech Support")
axes[1, 1].tick_params(axis="x", rotation=0)

plt.tight_layout()
plt.savefig(f"{OUT}/eda_overview.png", dpi=150)
plt.close()

# Correlation heatmap (numeric + encoded key categoricals)
corr_df = df.copy()
corr_df["Churn_bin"] = (corr_df["Churn"] == "Yes").astype(int)
corr_df["Contract_bin"] = corr_df["Contract"].map({"Month-to-month": 0, "One year": 1, "Two year": 2})
corr_df["TechSupport_bin"] = (corr_df["TechSupport"] == "Yes").astype(int)
corr_df["OnlineSecurity_bin"] = (corr_df["OnlineSecurity"] == "Yes").astype(int)
num_cols = ["tenure", "MonthlyCharges", "TotalCharges", "Contract_bin",
            "TechSupport_bin", "OnlineSecurity_bin", "SeniorCitizen", "Churn_bin"]

plt.figure(figsize=(8, 6))
sns.heatmap(corr_df[num_cols].corr(), annot=True, fmt=".2f", cmap="RdBu_r", center=0, vmin=-1, vmax=1)
plt.title("Correlation Matrix (key features vs. Churn)")
plt.tight_layout()
plt.savefig(f"{OUT}/eda_correlation.png", dpi=150)
plt.close()

print("EDA charts saved.")


# ---------------------------------------------------------------------------
# 3. Preprocessing
# ---------------------------------------------------------------------------
model_df = df.drop(columns=["customerID"]).copy()
model_df["Churn"] = (model_df["Churn"] == "Yes").astype(int)

cat_cols = model_df.select_dtypes(include="object").columns.tolist()
for c in cat_cols:
    model_df[c] = LabelEncoder().fit_transform(model_df[c])

X = model_df.drop(columns=["Churn"])
y = model_df["Churn"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


# ---------------------------------------------------------------------------
# 4. Modeling
# ---------------------------------------------------------------------------
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
    "Random Forest": RandomForestClassifier(n_estimators=300, max_depth=8, random_state=42, class_weight="balanced"),
}
if HAS_XGB:
    models["XGBoost"] = xgb.XGBClassifier(
        n_estimators=300, max_depth=4, learning_rate=0.05,
        eval_metric="logloss", random_state=42
    )
else:
    # Gradient Boosting stands in for XGBoost when the xgboost package
    # isn't installed in this environment; swap back to xgb.XGBClassifier
    # if you have it available locally (pip install xgboost).
    models["Gradient Boosting (XGBoost stand-in)"] = GradientBoostingClassifier(
        n_estimators=300, max_depth=3, learning_rate=0.05, random_state=42
    )

results = []
roc_data = {}
fitted = {}

for name, model in models.items():
    use_scaled = name == "Logistic Regression"
    Xtr = X_train_scaled if use_scaled else X_train
    Xte = X_test_scaled if use_scaled else X_test

    model.fit(Xtr, y_train)
    fitted[name] = model
    preds = model.predict(Xte)
    proba = model.predict_proba(Xte)[:, 1]

    acc = accuracy_score(y_test, preds)
    rec = recall_score(y_test, preds)
    prec = precision_score(y_test, preds)
    f1 = f1_score(y_test, preds)
    auc = roc_auc_score(y_test, proba)

    results.append({"Model": name, "Accuracy": acc, "Precision": prec,
                     "Recall": rec, "F1": f1, "ROC_AUC": auc})

    fpr, tpr, _ = roc_curve(y_test, proba)
    roc_data[name] = (fpr, tpr, auc)

    print(f"\n=== {name} ===")
    print(classification_report(y_test, preds, target_names=["No Churn", "Churn"]))

results_df = pd.DataFrame(results).sort_values("ROC_AUC", ascending=False)
results_df.to_csv(f"{OUT}/model_comparison.csv", index=False)
print("\nModel comparison:\n", results_df.to_string(index=False))


# ---------------------------------------------------------------------------
# 5. Evaluation plots
# ---------------------------------------------------------------------------
plt.figure(figsize=(7, 6))
for name, (fpr, tpr, auc) in roc_data.items():
    plt.plot(fpr, tpr, label=f"{name} (AUC = {auc:.3f})", linewidth=2)
plt.plot([0, 1], [0, 1], "k--", alpha=0.4, label="Random")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curves - Model Comparison")
plt.legend(loc="lower right")
plt.tight_layout()
plt.savefig(f"{OUT}/roc_curves.png", dpi=150)
plt.close()

# Confusion matrix for best model
best_name = results_df.iloc[0]["Model"]
best_model = fitted[best_name]
Xte_best = X_test_scaled if best_name == "Logistic Regression" else X_test
cm = confusion_matrix(y_test, best_model.predict(Xte_best))

plt.figure(figsize=(5, 4.5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["No Churn", "Churn"], yticklabels=["No Churn", "Churn"])
plt.title(f"Confusion Matrix - {best_name}")
plt.ylabel("Actual")
plt.xlabel("Predicted")
plt.tight_layout()
plt.savefig(f"{OUT}/confusion_matrix_best_model.png", dpi=150)
plt.close()

# Feature importance (tree-based best model, or RF as fallback)
importance_source = best_model if hasattr(best_model, "feature_importances_") else fitted["Random Forest"]
importances = pd.Series(importance_source.feature_importances_, index=X.columns).sort_values(ascending=False).head(12)

plt.figure(figsize=(8, 6))
importances.iloc[::-1].plot(kind="barh", color="#3498db")
plt.title(f"Top Feature Importances ({best_name if hasattr(best_model,'feature_importances_') else 'Random Forest'})")
plt.xlabel("Importance")
plt.tight_layout()
plt.savefig(f"{OUT}/feature_importance.png", dpi=150)
plt.close()

print("\nAll evaluation charts saved to", OUT)
print(f"Best model by ROC-AUC: {best_name} (AUC = {results_df.iloc[0]['ROC_AUC']:.3f})")
