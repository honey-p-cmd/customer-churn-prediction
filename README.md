# 📉 Customer Churn Prediction

**Live demo:** <your https://customer-churn-prediction-ee4ftuf4ujjez8hwn4cjzb.streamlit.app/>

## Problem
Telecom company loses ~26% of customers; goal is to predict churners and target retention spend.

## Key findings
- Month-to-month contracts churn at X% vs Y% for two-year
- (add 3-4 more with numbers)

## Results
| Model | ROC-AUC | Recall | Precision | F1 |
|---|---|---|---|---|
LogReg	| 0.845	| 0.795	| 0.524	| 0.632
RandomForest	| 0.825	| 0.568	| 0.598	| 0.582
XGBoost	| 0.819	| 0.564	| 0.588	| 0.576

**Business impact:** At threshold 0.45, catches 267% of churners, est. $16650 profit per 1,400 customers
(assumes CLV $500, offer cost $50, 30% save rate).

## Screenshots
![eval](images/evaluation.png) ![shap](images/shap_summary.png)

## Tech stack
Python, Pandas, Scikit-learn, XGBoost, imbalanced-learn (SMOTE), SHAP, Streamlit

## Workflow
Data cleaning → EDA → Feature engineering → Pipeline + SMOTE → Model comparison →
Tuning → Evaluation → SHAP → Threshold optimization → Streamlit deployment

## Run locally
pip install -r requirements.txt
streamlit run app.py

## Limitations & next steps
- Static dataset, needs drift monitoring
- Correlation ≠ causation, so validate offers via A/B test
- Next: uplift modeling, survival analysis, MLflow tracking
