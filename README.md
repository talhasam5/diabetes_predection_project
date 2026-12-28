# Diabetes classification · model comparison

[![Open live Streamlit demo](https://img.shields.io/badge/Streamlit-Open%20live%20demo-08796D?style=for-the-badge&logo=streamlit&logoColor=white)](https://diabetespredectionpro.streamlit.app/)

[Explore the dashboard](https://diabetespredectionpro.streamlit.app/) · Open **Try a sample** and click **Run XGBoost** to score a fictional record.

Four classifiers, one simple baseline and an interactive Streamlit dashboard.
The question is how well eight features predict a dataset label. The model does
not forecast future onset and has no clinical validation.

## Results

The first score is mean F1 from five stratified training folds. All remaining
columns use the same 18,807 held-out rows, including 1,696 positive labels.
AP stands for average precision.

| Model | CV F1 | Accuracy | Precision | Recall | F1 | ROC AUC | AP |
|---|---:|---:|---:|---:|---:|---:|---:|
| XGBoost | 80.50% | 97.09% | 98.73% | 68.57% | 80.93% | 0.9772 | 0.8863 |
| Histogram gradient boosting | 80.44% | 97.08% | 97.75% | 69.22% | 81.05% | 0.9766 | 0.8842 |
| Random forest | 80.37% | 97.05% | 99.05% | 67.98% | 80.63% | 0.9700 | 0.8747 |
| Logistic regression | 72.90% | 95.92% | 87.12% | 64.21% | 73.93% | 0.9597 | 0.8208 |
| Majority baseline | 0.00% | 90.98% | 0.00% | 0.00% | 0.00% | 0.5000 | 0.0902 |

**XGBoost** was selected by mean validation F1 before comparing test scores.
The top two validation scores differ by only 0.06 percentage points. On the test
split, histogram gradient boosting found 11 more positive records and produced
12 more false positives. It had the highest test F1. The scores are close and do
not establish a statistically significant winner. The test split was previously
used in the earlier single-model project, so this is an internal benchmark.

| XGBoost | Predicted 0 | Predicted 1 |
|---|---:|---:|
| Actual 0 | 17,096 | 15 |
| Actual 1 | 533 | 1,163 |

The always-negative baseline has zero recall. Undefined precision is recorded
as zero. [Full fold scores and confusion matrices](artifacts/metrics.json)

## Run the dashboard

Use Python 3.12 on a 64-bit machine. From the repository root:

```bash
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# macOS or Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run streamlit_app.py
```

Open http://localhost:8501. Switch models to inspect errors, compare metrics,
download the table, explore SHAP or try XGBoost on a fictional record.
Use invented data only. The app loads a saved pipeline and precomputed scores.
Only load joblib files from a trusted source.

## Reproduce the experiment

```bash
python -m src.components.model_trainer
python -m src.components.explain
python -m unittest -v
python -m src.predict artifacts/test.csv > predictions.csv
```

Each fold fits its own preprocessing. All candidates use identical stratified
folds (shuffle seed 42) and default decision rules. Logistic regression uses
up to 1,000 iterations. The forest uses 100 trees of depth up to 14. Histogram
boosting uses 100 rounds without early stopping. XGBoost uses 100 rounds,
depth 5 and learning rate 0.1. The trainer refits each candidate on all training
rows and saves the selected pipeline. CSV prediction uses the eight feature
columns below and ignores the target.

## Interpreting XGBoost

[Tree SHAP](artifacts/importance.json) uses 500 randomly sampled test rows
(seed 42). For each original feature, signed contributions from its encoded
columns are summed per row before averaging absolute magnitudes. The largest
values in log-odds units were HbA1c (2.706), blood glucose (1.724) and age
(0.571). These explain model behavior, not causal effects. Lab values may
be closely related to how labels were assigned.

## Data and limitations

- [Input CSV](notebook/data/diabetes_prediction_dataset.csv) contains 100,000 rows. See the [exploratory notebook](notebook/EDA.ipynb). To explore it interactively, install JupyterLab separately and launch it from the notebook directory.
- Existing cleaning removes 2,101 records with age below 2, then 3,849 duplicate rows and 18 records labeled Other in gender. This leaves 94,032 records. These exclusions limit generalization.
- Stratified 80/20 split with seed 42 gives 75,225 training rows and 18,807 test rows. No identical full rows overlap. Patient independence cannot be established without identifiers.
- The pipeline fits scaling on age, bmi, HbA1c_level and blood_glucose_level, one-hot encodes gender and smoking_history, and passes hypertension and heart_disease through as binary flags. The target is diabetes.
- This is one internal split. Lab measurements may be closely related to how labels were assigned. External performance, subgroup reliability and clinical suitability have not been established.
