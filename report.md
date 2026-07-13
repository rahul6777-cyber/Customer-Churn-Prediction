# Customer Churn Prediction — Report

## Data
7,043 customers, 21 features, generated to match the structure and known
churn drivers of the public **IBM Telco Customer Churn** dataset (contract
type, tenure, monthly/total charges, internet & add-on services, payment
method, demographics). Overall churn rate: **33.4%**.

*(This sandbox has no internet access, so the real CSV couldn't be
downloaded — swap `DATA_PATH` in the script for the real file and the rest
of the pipeline runs unchanged.)*

## EDA highlights (`eda_overview.png`, `eda_correlation.png`)
- **Contract type is the single strongest churn signal**: month-to-month
  customers churn far more than one- or two-year contract holders.
- **Low tenure = high risk.** Churn is heavily concentrated in the first
  ~12 months, then drops off sharply.
- **Higher monthly charges correlate with churn**, especially for fiber
  customers without security/support add-ons.
- Customers **without Tech Support or Online Security** churn at
  noticeably higher rates than those with these add-ons, within the same
  internet service tier.

## Modeling
Three classifiers were trained on an encoded/scaled 75/25 train-test split:
Logistic Regression, Random Forest, and Gradient Boosting (XGBoost
stand-in — the `xgboost` package isn't installable in this offline sandbox;
the script auto-detects and uses real `xgboost` if available).

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.671 | 0.505 | **0.726** | 0.596 | **0.752** |
| Gradient Boosting (XGB stand-in) | **0.719** | **0.608** | 0.451 | 0.518 | 0.746 |
| Random Forest | 0.678 | 0.514 | 0.650 | 0.574 | 0.740 |

**Best by ROC-AUC: Logistic Regression (0.752).** Its high recall (73%) is
particularly valuable for churn: missing a churner (false negative) is
usually costlier than a false alarm, since it means a lost customer with no
retention outreach.

## Key artifacts
- `eda_overview.png`, `eda_correlation.png` — exploratory charts
- `roc_curves.png` — ROC comparison across all 3 models
- `confusion_matrix_best_model.png` — confusion matrix for the best model
- `feature_importance.png` — top drivers of predicted churn
- `model_comparison.csv` — full metrics table
- `telco_churn_data.csv` — the dataset used

## Recommendations
1. Target month-to-month, low-tenure, high-monthly-charge customers with
   retention offers (discounted upgrade to annual contracts).
2. Bundle Tech Support / Online Security into onboarding for fiber
   customers — both are associated with meaningfully lower churn.
3. Use the Logistic Regression model's churn probability score to prioritize
   a retention-team call list, since it has the best recall for identifying
   at-risk customers.
