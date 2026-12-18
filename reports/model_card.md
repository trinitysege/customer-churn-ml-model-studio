# Model card — synthetic churn baseline

## Intended demonstration
This model-development exercise demonstrates tabular classification, preprocessing pipelines, stratified train/test validation, baseline comparison and threshold analysis.

## Data
The included 950-row dataset is synthetic and generated deterministically by `scripts/generate_sample_data.py`. It is not sourced from customers or a business.

## Models
- Logistic regression with balanced class weights.
- Random forest with balanced class weights.
- Numeric median imputation/scaling and categorical most-frequent imputation/one-hot encoding are fitted inside each training pipeline.

## Evaluation
The app reports hold-out accuracy, precision, recall, F1 and ROC-AUC, and lets the reviewer change the classification threshold. The single split is a learning demonstration, not a robust performance estimate.

## Limitations
The labels are created from an artificial rule; measured performance reflects that rule. There is no temporal validation, calibration, fairness/privacy assessment, model monitoring, human workflow integration or production deployment. Do not use scores to make real customer decisions.
