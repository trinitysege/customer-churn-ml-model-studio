"""Reproducible churn-classification baselines on tabular customer data."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score,roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder,StandardScaler

NUMERIC_FEATURES=["tenure_months","monthly_charges","support_calls_90d","late_payments_6m","add_on_services"]
CATEGORICAL_FEATURES=["contract_type","internet_service","autopay","payment_method"]
FEATURES=NUMERIC_FEATURES+CATEGORICAL_FEATURES
REQUIRED=set(["customer_id","churn",*FEATURES])

def validate_data(df:pd.DataFrame)->list[str]:
    missing=sorted(REQUIRED-set(df.columns))
    if missing:return [f"Missing required columns: {', '.join(missing)}"]
    errors=[]
    if df.customer_id.isna().any() or df.customer_id.duplicated().any():errors.append("customer_id must be present and unique")
    target=set(pd.to_numeric(df.churn,errors="coerce").dropna().unique())
    if df.churn.isna().any() or not target.issubset({0,1}):errors.append("churn target must contain only 0 or 1")
    for c in NUMERIC_FEATURES:
        if pd.to_numeric(df[c],errors="coerce").isna().any():errors.append(f"{c} must be numeric")
    return errors

def _pipeline(estimator):
    numeric=Pipeline([("imputer",SimpleImputer(strategy="median")),("scale",StandardScaler())])
    categorical=Pipeline([("imputer",SimpleImputer(strategy="most_frequent")),("onehot",OneHotEncoder(handle_unknown="ignore"))])
    prep=ColumnTransformer([("numeric",numeric,NUMERIC_FEATURES),("categorical",categorical,CATEGORICAL_FEATURES)])
    return Pipeline([("preprocess",prep),("model",estimator)])

def train_models(df:pd.DataFrame,test_size:float=0.25,random_state:int=42)->dict:
    errors=validate_data(df)
    if errors:raise ValueError("; ".join(errors))
    if not 0.15<=test_size<=0.4:raise ValueError("test_size must be between 0.15 and 0.40")
    X=df[FEATURES].copy(); y=pd.to_numeric(df.churn).astype(int)
    X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=test_size,random_state=random_state,stratify=y)
    candidates={
      "Logistic Regression":LogisticRegression(max_iter=1200,class_weight="balanced"),
      "Random Forest":RandomForestClassifier(n_estimators=140,min_samples_leaf=3,class_weight="balanced",random_state=random_state)
    }
    results={}
    for name,estimator in candidates.items():
        model=_pipeline(estimator); model.fit(X_train,y_train)
        prob=model.predict_proba(X_test)[:,1]; pred=(prob>=0.5).astype(int)
        metrics={"accuracy":float(accuracy_score(y_test,pred)),"precision":float(precision_score(y_test,pred,zero_division=0)),
                 "recall":float(recall_score(y_test,pred,zero_division=0)),"f1":float(f1_score(y_test,pred,zero_division=0)),
                 "roc_auc":float(roc_auc_score(y_test,prob))}
        results[name]={"pipeline":model,"metrics":metrics,"probabilities":prob,"X_test":X_test,"y_test":y_test}
    best=max(results,key=lambda n:results[n]["metrics"]["roc_auc"])
    return {"models":results,"best_model":best,"train_rows":len(X_train),"test_rows":len(X_test),"random_state":random_state}

def threshold_predictions(pipeline,X:pd.DataFrame,threshold:float=0.5)->np.ndarray:
    if not 0.0<=threshold<=1.0:raise ValueError("threshold must be between 0 and 1")
    return (pipeline.predict_proba(X[FEATURES])[:,1]>=threshold).astype(int)

def score_records(pipeline,records:pd.DataFrame)->pd.DataFrame:
    missing=sorted(set(FEATURES)-set(records.columns))
    if missing:raise ValueError(f"Missing scoring features: {', '.join(missing)}")
    output=records[FEATURES].copy()
    output["churn_probability"]=pipeline.predict_proba(records[FEATURES])[:,1]
    output["predicted_churn_50pct"]=(output.churn_probability>=0.5).astype(int)
    return output

def load_sample_data(path=None)->pd.DataFrame:
    p=Path(path) if path else Path(__file__).parent/"data"/"customer_churn_synthetic.csv"
    return pd.read_csv(p)
