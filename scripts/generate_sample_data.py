"""Regenerate a deterministic 950-row synthetic churn dataset."""
import csv
from pathlib import Path

CONTRACTS=["Month-to-month","One year","Two year"]
INTERNET=["Fiber","DSL","None"]
AUTOPAY=["Yes","No"]
PAYMENTS=["Electronic check","Credit card","Bank transfer","Mailed check"]

def main():
    rows=[]
    for i in range(1,951):
        tenure=(i*7)%72+1
        charges=30+((i*13)%120)
        calls=(i*3)%8
        late=(i*5)%6
        addons=(i*2)%5
        contract=CONTRACTS[i%3]
        risk=(calls>=5 and late>=2) or late>=4 or (contract=="Month-to-month" and tenure<18 and charges>70) or (contract=="Month-to-month" and calls>=3 and tenure<30) or ((i*17)%37==0)
        rows.append({"customer_id":f"CUST-{i:05d}","tenure_months":tenure,"monthly_charges":charges,
          "support_calls_90d":calls,"late_payments_6m":late,"add_on_services":addons,
          "contract_type":contract,"internet_service":INTERNET[(i*2)%3],
          "autopay":AUTOPAY[i%2],"payment_method":PAYMENTS[(i*3)%4],"churn":int(bool(risk))})
    out=Path(__file__).resolve().parents[1]/"data"/"customer_churn_synthetic.csv"
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.open("w",newline="",encoding="utf-8") as handle:
        writer=csv.DictWriter(handle,fieldnames=rows[0].keys());writer.writeheader();writer.writerows(rows)
    print(f"Wrote {len(rows)} synthetic records to {out}")

if __name__=="__main__": main()
