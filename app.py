import streamlit as st, pandas as pd, numpy as np, joblib, json, shap
import matplotlib.pyplot as plt
from features import add_features   # needed so the pickle can load

st.set_page_config(page_title="Churn Predictor", page_icon="📉", layout="wide")

@st.cache_resource
def load():
    model = joblib.load('models/churn_pipeline.pkl')
    thr = json.load(open('models/config.json'))['threshold']
    return model, thr

model, THR = load()

st.title("📉 Customer Churn Predictor")
st.caption("Predict which customers are likely to leave and see why.")

OPTS = {
    'gender': ['Female', 'Male'], 'Partner': ['Yes', 'No'], 'Dependents': ['Yes', 'No'],
    'PhoneService': ['Yes', 'No'], 'MultipleLines': ['No', 'Yes', 'No phone service'],
    'InternetService': ['Fiber optic', 'DSL', 'No'],
    'OnlineSecurity': ['No', 'Yes', 'No internet service'],
    'OnlineBackup': ['No', 'Yes', 'No internet service'],
    'DeviceProtection': ['No', 'Yes', 'No internet service'],
    'TechSupport': ['No', 'Yes', 'No internet service'],
    'StreamingTV': ['No', 'Yes', 'No internet service'],
    'StreamingMovies': ['No', 'Yes', 'No internet service'],
    'Contract': ['Month-to-month', 'One year', 'Two year'],
    'PaperlessBilling': ['Yes', 'No'],
    'PaymentMethod': ['Electronic check', 'Mailed check',
                      'Bank transfer (automatic)', 'Credit card (automatic)'],
}

def explain(row):
    Xf = model.named_steps['features'].transform(row)
    Xt = model.named_steps['prep'].transform(Xf)
    names = model.named_steps['prep'].get_feature_names_out()
    sv = shap.TreeExplainer(model.named_steps['model']).shap_values(Xt)[0]
    s = pd.Series(sv, index=names).sort_values(key=abs, ascending=False).head(8)[::-1]
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.barh(s.index, s.values, color=['#c44e52' if v > 0 else '#4c72b0' for v in s.values])
    ax.set_title("Top factors (red = increases churn risk)")
    plt.tight_layout()
    return fig

tab1, tab2 = st.tabs(["Single customer", "Batch upload (CSV)"])

with tab1:
    c1, c2, c3 = st.columns(3)
    inp = {}
    keys = list(OPTS)
    for i, k in enumerate(keys):
        with [c1, c2, c3][i % 3]:
            inp[k] = st.selectbox(k, OPTS[k])
    with c1:
        inp['SeniorCitizen'] = int(st.checkbox("Senior citizen"))
        inp['tenure'] = st.slider("Tenure (months)", 0, 72, 12)
    with c2:
        inp['MonthlyCharges'] = st.number_input("Monthly charges", 18.0, 120.0, 70.0)
    with c3:
        inp['TotalCharges'] = st.number_input("Total charges", 0.0, 9000.0, 800.0)

    if st.button("Predict churn risk", type="primary"):
        row = pd.DataFrame([inp])
        p = model.predict_proba(row)[0, 1]
        a, b = st.columns([1, 2])
        with a:
            st.metric("Churn probability", f"{p:.1%}")
            if p >= THR:
                st.error("🔴 High risk: recommend retention offer")
            else:
                st.success("🟢 Low risk")
        with b:
            st.pyplot(explain(row))

with tab2:
    up = st.file_uploader("Upload CSV with the same columns as the training data", type='csv')
    if up:
        d = pd.read_csv(up)
        d['TotalCharges'] = pd.to_numeric(d['TotalCharges'], errors='coerce').fillna(0)
        feats = d.drop(columns=[c for c in ['customerID', 'Churn'] if c in d.columns])
        d['churn_probability'] = model.predict_proba(feats)[:, 1]
        d['high_risk'] = d['churn_probability'] >= THR
        d = d.sort_values('churn_probability', ascending=False)
        st.dataframe(d.head(100))
        st.download_button("Download results", d.to_csv(index=False), "churn_scores.csv")
