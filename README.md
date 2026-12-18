# Customer Churn — ML Model Development Studio


> **Portfolio directory:** [View the complete AI & Data Work Portfolio](https://github.com/trinitysege/python-data-annotation-validation-tool/blob/main/EMPLOYER_PORTFOLIO.md) for all 12 demonstrations, role mapping and live app links.

[![Python CI](https://github.com/trinitysege/customer-churn-ml-model-studio/actions/workflows/ci.yml/badge.svg)](https://github.com/trinitysege/customer-churn-ml-model-studio/actions/workflows/ci.yml)

A practical, end-to-end tabular machine-learning project. It validates a labelled customer dataset, creates a stratified train/test split, fits two baseline classification pipelines, compares evaluation metrics, explores the classification threshold, inspects model features and scores a hypothetical customer record.

> **Critical limitation:** the included 950-row dataset is synthetic. The evaluation metrics are calculated on one held-out split from that synthetic dataset. They are not evidence of performance on real customers, not a production-ready churn model, and not suitable for automated customer decisions.


## Live demo

[Open the deployed Streamlit application](https://trinitysege-customer-churn-ml-model-studio-app-rhnh94.streamlit.app/)

## What this demonstrates

- Reproducible train/test splitting with a fixed random seed and class stratification.
- Numeric preprocessing (median imputation and scaling) and categorical preprocessing (most-frequent imputation and one-hot encoding).
- Two interpretable baseline candidates: logistic regression and random forest.
- Hold-out ROC-AUC, accuracy, precision, recall and F1 comparison.
- Adjustable classification threshold with a confusion matrix.
- ROC curve, feature-importance view and an interactive single-record scoring example.
- Tests for validation, training, metrics, threshold handling, unseen categorical values and inference inputs.

## Visual previews

**Model development workflow**

![ROC curve for the selected sample baseline](assets/roc_curve_preview.svg)

**Baseline model comparison**

![Feature importance from the selected sample baseline](assets/feature_importance_preview.svg)

These SVG previews describe the model workflow and the baseline candidates. The Streamlit app trains the models and calculates hold-out metrics when the experiment is run.

## Run locally

```bash
git clone https://github.com/trinitysege/customer-churn-ml-model-studio.git
cd customer-churn-ml-model-studio
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Load the included `data/customer_churn_synthetic.csv`, choose the test split and random seed, then select **Train and compare baseline models**.

## Dataset fields

| Field | Type | Description |
|---|---|---|
| `customer_id` | Identifier | Synthetic row ID; not used as a model feature |
| `tenure_months` | Numeric | Simulated subscription tenure |
| `monthly_charges` | Numeric | Simulated recurring charge |
| `support_calls_90d` | Numeric | Support contacts in the previous 90 days |
| `late_payments_6m` | Numeric | Late-payment count in the previous 6 months |
| `add_on_services` | Numeric | Count of optional services |
| `contract_type` | Categorical | Month-to-month, one year or two year |
| `internet_service` | Categorical | Fiber, DSL or None |
| `autopay` | Categorical | Yes or No |
| `payment_method` | Categorical | Synthetic payment-method category |
| `churn` | Binary target | 1 = churn in the simulated outcome; 0 = no churn |

`customer_id` is deliberately excluded from `FEATURES` to avoid learning from an arbitrary identifier.

## Example baseline result (synthetic sample)

The app compares both candidates on a stratified hold-out set and selects the higher ROC-AUC baseline for inspection. The metrics depend on the sample, split, random seed and installed library versions; they describe only this synthetic dataset. See `reports/model_card.md` for scope and limitations.

## Evaluation approach

- The target is stratified during splitting to preserve class proportions in train and test subsets.
- Preprocessing is fitted inside each scikit-learn pipeline, preventing imputation/scaling/encoding from being learned from the test subset.
- ROC-AUC is used to rank the demonstration baselines; threshold-dependent metrics are recalculated as the slider changes.
- The default 0.50 threshold is not asserted to be optimal. The right operating threshold depends on intervention cost, false-positive burden, missed churn and business constraints.
- Feature-importance values are model-specific signals, not causal explanations.

## Tests and CI

```bash
python -m pytest -q
```

GitHub Actions installs the requirements and runs the automated tests on pushes, pull requests and manual dispatch. The badge above becomes active after the repository is published and CI completes.

## Practical role simulation

**Scenario:** an ML developer receives a labelled customer table and must establish a transparent baseline before proposing a more complex model. They inspect schema and target balance, split the data, build preprocessing/model pipelines, compare two candidates, inspect false positives and false negatives at different thresholds, and demonstrate how one new record is scored. They document caveats before suggesting any operational use.

## What the result demonstrates

The project shows a complete, repeatable baseline-ML workflow with a clean separation between preprocessing, model fitting, evaluation and inference. It is a portfolio-scale experiment, not a cloud training platform, model registry, production API or monitored deployment.

## Production-readiness work not included

A real model would require representative and lawfully collected data, target/window definition, leakage and drift analysis, temporal validation, calibration, fairness and privacy review, explainability appropriate to the use case, human oversight, model registry/versioning, monitoring, rollback, retraining criteria and documented business acceptance tests.
