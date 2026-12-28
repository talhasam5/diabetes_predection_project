"""Streamlit dashboard for the frozen experiment. No fitting on page loads."""
import json
from pathlib import Path

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).parent
OUT = ROOT / "artifacts"
NAMES = {"xgboost": "XGBoost", "hist_gradient_boosting": "Histogram GB",
         "random_forest": "Random forest", "logistic_regression": "Logistic regression",
         "majority_baseline": "Majority baseline"}
st.set_page_config(page_title="Diabetes classification | Talha Jahangir", layout="wide")
report = json.loads((OUT / "metrics.json").read_text())
winner = report["selected"]
cv = report["cv"]


@st.cache_resource
def load_pipeline():
    return joblib.load(OUT / "diabetes.joblib")


def bars(labels, values, title, domain, fmt):
    data = pd.DataFrame({"Label": labels, "Value": values})
    base = alt.Chart(data).encode(
        y=alt.Y("Label:N", sort="-x", title=None, axis=alt.Axis(labelLimit=160)),
        x=alt.X("Value:Q", title=title, scale=alt.Scale(domain=domain),
                axis=alt.Axis(format=fmt, tickCount=4)),
        tooltip=["Label", alt.Tooltip("Value:Q", format=fmt)])
    chart = base.mark_bar(color="#08796D", cornerRadiusEnd=4, size=20) + base.mark_text(
        align="left", dx=5, color="#16333C").encode(text=alt.Text("Value:Q", format=fmt))
    st.altair_chart(chart.properties(height=40 * len(labels)), width="stretch")


st.caption("TALHA JAHANGIR   /   MACHINE LEARNING PORTFOLIO")
st.title("Diabetes classification")
st.write("Compare four classifiers and a majority baseline on the same records.")
st.caption("94,032 cleaned records  ·  75,225 training  ·  18,807 test  ·  9.02% positive in test")
overview, compare, explain, demo = st.tabs(
    ["Test results", "Model comparison", "SHAP importance", "Try a sample"])

with overview:
    key = st.selectbox("Inspect model", list(NAMES), format_func=NAMES.get)
    row = report[key]
    cols = st.columns(4)
    for col, metric in zip(cols, ["accuracy", "precision", "recall", "f1"]):
        col.metric(metric.capitalize(), f"{row[metric]:.2%}", border=True)
    (tn, fp), (fn, tp) = row["confusion_matrix"]
    left, right = st.columns([3, 2], gap="large")
    with left:
        st.subheader("Confusion matrix")
        st.dataframe(pd.DataFrame([[tn, fp], [fn, tp]],
                     columns=["Predicted 0", "Predicted 1"],
                     index=["Actual 0", "Actual 1"]), width="stretch")
        st.caption("0 = negative label   ·   1 = positive label")
    with right:
        st.subheader("Positive cases")
        st.progress(tp / (tp + fn))
        st.write(f"**{tp:,} detected** out of {tp + fn:,}. The model missed {fn:,} and flagged {fp:,} negatives.")
        st.caption(f"ROC AUC {row['roc_auc']:.4f}   ·   Average precision {row['average_precision']:.4f}")

with compare:
    st.subheader("Validation and test results")
    st.write(f"{NAMES[winner]} was selected by mean F1 across five stratified training folds.")
    metric = st.radio("Test metric", ["F1", "Recall", "Precision", "Accuracy"], horizontal=True)
    bars(list(NAMES.values()), [report[n][metric.lower()] for n in NAMES],
         "Test " + metric, [0, 1.15], ".1%")
    table = pd.DataFrame([{"Model": label, "CV F1": np.mean(cv[n]["f1"]),
                           **{m: report[n][m] for m in ("f1", "precision", "recall",
                                                       "accuracy", "roc_auc", "average_precision")}}
                          for n, label in NAMES.items()])
    st.dataframe(table.round(4), hide_index=True, width="stretch")
    st.download_button("Download comparison CSV", table.to_csv(index=False),
                       "model_comparison.csv", "text/csv")
    st.caption("Histogram GB has the highest test F1. The test ranking did not determine selection.")

with explain:
    st.subheader(f"{NAMES[winner]} · Global feature importance")
    st.write("Which inputs had the largest average effect on the model score?")
    importance = json.loads((OUT / "importance.json").read_text())
    bars([name.replace("_", " ") for name in importance], list(importance.values()),
         "Mean absolute SHAP value (log-odds)", [0, max(importance.values()) * 1.25], ".2f")
    st.caption("500 sampled test rows. Encoded columns are grouped before taking absolute values. "
               "Magnitude does not show direction or establish causality.")

with demo:
    st.subheader("Explore a fictional record")
    st.write("Use invented values only. This demo classifies dataset labels and is unsuitable for diagnosis.")
    with st.form("sample"):
        a, b = st.columns(2)
        age = a.slider("Age", 2, 80, 46)
        bmi = a.number_input("BMI", 10.0, 96.0, 27.3)
        hba = a.number_input("HbA1c level", 3.5, 9.0, 5.7, 0.1)
        glucose = a.number_input("Blood glucose level", 80, 300, 130)
        gender = b.selectbox("Gender as encoded in training", ["Female", "Male"])
        smoking = b.selectbox("Smoking history", ["No Info", "current", "never", "ever", "former", "not current"])
        hypertension = b.checkbox("Hypertension flag")
        heart = b.checkbox("Heart disease flag")
        submit = st.form_submit_button("Run XGBoost", type="primary")
    if submit:
        sample = pd.DataFrame([dict(age=age, bmi=bmi, HbA1c_level=hba,
                                    blood_glucose_level=glucose, gender=gender,
                                    smoking_history=smoking, hypertension=int(hypertension),
                                    heart_disease=int(heart))])
        model = load_pipeline()
        score = model.predict_proba(sample)[0, 1]
        st.info(f"Predicted label {model.predict(sample)[0]}  ·  Class 1 score {score:.4f}")
        st.caption("This is a model score, not a calibrated personal risk estimate.")

st.divider()
st.markdown("[Source code and methodology](https://github.com/talhasam5/diabetes_predection_project)"
            "  ·  Educational project")
