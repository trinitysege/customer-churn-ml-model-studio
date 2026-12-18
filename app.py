from __future__ import annotations
import pandas as pd
import streamlit as st
from sklearn.metrics import confusion_matrix
from churn_model import load_sample_data,validate_data,train_models,threshold_predictions,score_records,FEATURES

st.set_page_config(page_title="Customer Churn ML Studio",page_icon="🧪",layout="wide")
st.title("Customer Churn — ML Model Development Studio")
st.caption("A reproducible experiment: validate → split → train baselines → compare → inspect threshold → score a new record.")
uploaded=st.sidebar.file_uploader("Upload labelled customer CSV",type=["csv"])
test_size=st.sidebar.slider("Test-set fraction",0.15,0.40,0.25,0.05)
seed=st.sidebar.number_input("Random seed",min_value=1,max_value=99999,value=42)
try: df=pd.read_csv(uploaded) if uploaded else load_sample_data()
except Exception as exc: st.error(f"Unable to load dataset: {exc}"); st.stop()
errors=validate_data(df)
if errors:
    for e in errors: st.error(e)
    st.stop()
st.success(f"Validated {len(df):,} labelled records. Churn rate: {df.churn.mean():.1%}.")
if st.button("Train and compare models",type="primary",use_container_width=True):
    try: st.session_state["experiment"]=train_models(df,test_size=float(test_size),random_state=int(seed))
    except Exception as exc: st.error(f"Training failed: {exc}")
experiment=st.session_state.get("experiment")
if experiment is None:
    st.info("Run the experiment to compare logistic regression and random forest on a stratified hold-out set.")
    st.stop()
st.subheader("1. Model comparison")
metric_rows=[{"model":name,**record["metrics"]} for name,record in experiment["models"].items()]
metrics=pd.DataFrame(metric_rows).sort_values("roc_auc",ascending=False)
st.dataframe(metrics.style.format({c:"{:.3f}" for c in ["accuracy","precision","recall","f1","roc_auc"]}),use_container_width=True,hide_index=True)
st.caption(f"Selected by hold-out ROC-AUC: {experiment['best_model']}. Split: {experiment['train_rows']} train / {experiment['test_rows']} test rows.")
selected=st.selectbox("Inspect model",list(experiment["models"]),index=list(experiment["models"]).index(experiment["best_model"]))
record=experiment["models"][selected]
threshold=st.slider("Classification threshold",0.05,0.95,0.50,0.05)
pred=threshold_predictions(record["pipeline"],record["X_test"],threshold)
cm=confusion_matrix(record["y_test"],pred,labels=[0,1])
st.subheader("2. Threshold analysis")
c=st.columns(3)
from sklearn.metrics import precision_score,recall_score,f1_score
c[0].metric("Precision",f"{precision_score(record['y_test'],pred,zero_division=0):.3f}")
c[1].metric("Recall",f"{recall_score(record['y_test'],pred,zero_division=0):.3f}")
c[2].metric("F1",f"{f1_score(record['y_test'],pred,zero_division=0):.3f}")
st.markdown("**Confusion matrix** (rows = actual 0/1, columns = predicted 0/1)")
st.dataframe(pd.DataFrame(cm,index=["Actual no churn","Actual churn"],columns=["Predicted no churn","Predicted churn"]),use_container_width=True)
st.subheader("3. Score a hypothetical customer")
with st.form("score_customer"):
    a,b=st.columns(2)
    with a:
        tenure=st.number_input("Tenure (months)",1,120,12)
        charges=st.number_input("Monthly charges",0.0,500.0,85.0)
        calls=st.number_input("Support calls in 90 days",0,30,3)
        late=st.number_input("Late payments in 6 months",0,30,1)
        addons=st.number_input("Add-on services",0,20,1)
    with b:
        contract=st.selectbox("Contract",["Month-to-month","One year","Two year"])
        internet=st.selectbox("Internet",["Fiber","DSL","None"])
        autopay=st.selectbox("Autopay",["Yes","No"])
        method=st.selectbox("Payment method",["Electronic check","Credit card","Bank transfer","Mailed check"])
    submitted=st.form_submit_button("Score customer")
if submitted:
    new=pd.DataFrame([{"tenure_months":tenure,"monthly_charges":charges,"support_calls_90d":calls,"late_payments_6m":late,"add_on_services":addons,"contract_type":contract,"internet_service":internet,"autopay":autopay,"payment_method":method}])
    scored=score_records(record["pipeline"],new)
    prob=float(scored.iloc[0].churn_probability)
    st.metric("Estimated churn probability",f"{prob:.1%}")
    st.write("Flagged at selected threshold." if prob>=threshold else "Below selected threshold.")
    st.dataframe(scored,use_container_width=True,hide_index=True)
st.caption("Synthetic demonstration only. This is not a validated customer-risk model or an automated decision system.")
