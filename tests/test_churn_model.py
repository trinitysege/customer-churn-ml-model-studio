import pandas as pd
import pytest
from churn_model import load_sample_data,validate_data,train_models,threshold_predictions,score_records,FEATURES

def test_sample_dataset_passes_validation():
    assert validate_data(load_sample_data())==[]

def test_duplicate_customer_id_is_rejected():
    df=load_sample_data().head(20).copy(); df.loc[df.index[1],"customer_id"]=df.iloc[0].customer_id
    assert any("unique" in e for e in validate_data(df))

def test_target_must_be_binary():
    df=load_sample_data().head(20).copy(); df.loc[df.index[0],"churn"]=2
    assert any("0 or 1" in e for e in validate_data(df))

def test_two_baselines_train_and_report_metrics():
    result=train_models(load_sample_data().head(240),test_size=.25,random_state=42)
    assert set(result["models"])=={"Logistic Regression","Random Forest"}
    for r in result["models"].values():
        assert 0<=r["metrics"]["roc_auc"]<=1
        assert 0<=r["metrics"]["f1"]<=1

def test_threshold_prediction_and_validation():
    result=train_models(load_sample_data().head(240),random_state=7)
    record=result["models"][result["best_model"]]
    pred=threshold_predictions(record["pipeline"],record["X_test"],.6)
    assert len(pred)==len(record["y_test"])
    with pytest.raises(ValueError): threshold_predictions(record["pipeline"],record["X_test"],1.2)

def test_single_record_scoring_returns_probability():
    result=train_models(load_sample_data().head(240),random_state=11)
    record=result["models"][result["best_model"]]
    row=load_sample_data()[FEATURES].head(1)
    scored=score_records(record["pipeline"],row)
    assert 0<=scored.iloc[0].churn_probability<=1
