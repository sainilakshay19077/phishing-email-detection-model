import argparse, re, sys
from pathlib import Path
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

URL = re.compile(r"https?://\S+|www\.\S+", re.I)
URGENT = ("urgent","immediately","suspended","verify","password","limited time","action required","expire","confirm","login")
SUSPICIOUS = ("prize","winner","claim","gift card","bank account","security alert","unusual activity","click here","wire transfer")
NUMERIC = ["url_count","has_ip_url","has_shortener","urgent_word_count","suspicious_word_count","exclamation_count","text_length"]

def extract(text):
    text=str(text); low=text.lower(); urls=URL.findall(text)
    return {"url_count":len(urls),
            "has_ip_url":int(bool(re.search(r"https?://(?:\d{1,3}\.){3}\d{1,3}",low))),
            "has_shortener":int(any(x in low for x in ("bit.ly","tinyurl.com","t.co","goo.gl"))),
            "urgent_word_count":sum(low.count(w) for w in URGENT),
            "suspicious_word_count":sum(low.count(w) for w in SUSPICIOUS),
            "exclamation_count":text.count("!"),"text_length":len(text)}

def features(texts):
    frame=pd.DataFrame({"email_text":texts.astype(str)})
    extra=pd.DataFrame([extract(x) for x in texts])
    for c in NUMERIC: frame[c]=extra[c]
    return frame

def pipeline():
    prep=ColumnTransformer([
        ("words",TfidfVectorizer(ngram_range=(1,2),max_features=5000,stop_words="english"),"email_text"),
        ("signals",Pipeline([("impute",SimpleImputer(strategy="median")),("scale",StandardScaler())]),NUMERIC)
    ])
    return Pipeline([("features",prep),("model",LogisticRegression(max_iter=1000,class_weight="balanced"))])

def train(a):
    df=pd.read_csv(a.dataset)
    if not {"email_text","label"}.issubset(df.columns): raise ValueError("CSV needs email_text,label columns")
    df=df.dropna(subset=["email_text","label"]).copy()
    df["label"]=df["label"].astype(str).str.lower().str.strip()
    if set(df.label)!={"phishing","safe"}: raise ValueError("Labels must be phishing and safe")
    X=features(df.email_text); y=df.label
    strat=y if y.value_counts().min()>=2 else None
    Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=a.test_size,random_state=42,stratify=strat)
    model=pipeline(); model.fit(Xtr,ytr); pred=model.predict(Xte)
    print("Accuracy:",round(accuracy_score(yte,pred),3))
    print("\\nClassification report:\\n",classification_report(yte,pred,zero_division=0))
    print("Confusion matrix (phishing, safe):\\n",confusion_matrix(yte,pred,labels=["phishing","safe"]))
    joblib.dump(model,a.model); print("\\nSaved model:",a.model)
    print("NOTE: included examples are synthetic demo data, not a real-world benchmark.")

def predict(a):
    model=joblib.load(a.model); x=features(pd.Series([a.email]))
    label=model.predict(x)[0]; print("Prediction:",label.upper())
    print("Confidence:",f"{max(model.predict_proba(x)[0]):.1%}")
    print("Do not rely on this prediction alone.")

p=argparse.ArgumentParser(description="Phishing email text classifier")
s=p.add_subparsers(dest="cmd",required=True)
t=s.add_parser("train"); t.add_argument("--dataset",default="phishing_emails.csv"); t.add_argument("--model",default="phishing_model.joblib"); t.add_argument("--test-size",type=float,default=.25); t.set_defaults(run=train)
q=s.add_parser("predict"); q.add_argument("--email",required=True); q.add_argument("--model",default="phishing_model.joblib"); q.set_defaults(run=predict)
if __name__=="__main__":
    a=p.parse_args()
    try: a.run(a)
    except Exception as e: print("Error:",e,file=sys.stderr); sys.exit(1)
