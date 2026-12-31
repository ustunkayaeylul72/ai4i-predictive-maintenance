"""Daha güçlü düzenlileştirme deneyi. Test örneklerinde tahmin yapılmaz."""
import os
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
import joblib
import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold, train_test_split, cross_val_predict
from sklearn.metrics import f1_score, recall_score, precision_score
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sensors import fields

data = pd.read_csv("ai4i2020.csv")
dev, holdout = train_test_split(data, stratify=data["Machine failure"], test_size=.2, random_state=42)
assert len(dev)==8000 and dev.index.intersection(holdout.index).empty
del data, holdout
X, y = dev[fields], dev["Machine failure"]
# clone tüm öğrenilmiş ağırlıkları kaldırır.
base = clone(joblib.load("model.joblib")["pipe"])
assert base.estimator.steps[-1][0] == "randomforestclassifier"
outer = list(StratifiedKFold(5, shuffle=True, random_state=42).split(X, y))
from pathlib import Path
import mlflow

# Aynı 5 dış kat. Her iç aramada en iyi F1'in 0,005 yakınındaki
# adaylar arasında önce yüksek recall, sonra düşük eğitim farkı.
configs = [(6,3,.8),(8,3,.8),(10,3,1.),(8,5,1.),(10,5,.8),(12,4,.9)]
cuts = np.arange(20,81,5)/100
def build(params):
    depth, leaf, features = params
    model = clone(base)
    model.estimator.steps[-1][1].set_params(n_estimators=80,max_depth=depth,
        min_samples_leaf=leaf,min_samples_split=2*leaf,max_features=features,max_samples=.8)
    return model

def metrics(y_true, p):
    positive = np.asarray(y_true)[:,None]==1
    alarms = p[:,None]>=cuts
    tp = (alarms & positive).sum(axis=0)
    return 2*tp/(alarms.sum(axis=0)+positive.sum()), tp/positive.sum()

details=[]
def search(idx,k):
    trials=[]
    inner = StratifiedKFold(3,shuffle=True,random_state=100+k)
    for params in configs:
        train_scores=[]
        prob=np.zeros(len(idx))
        for a,b in inner.split(X.iloc[idx], y.iloc[idx]):
            pipe=build(params).estimator.fit(X.iloc[idx[a]],y.iloc[idx[a]])
            prob[b]=pipe.predict_proba(X.iloc[idx[b]])[:,1]
            train_scores.append(metrics(y.iloc[idx[a]],pipe.predict_proba(X.iloc[idx[a]])[:,1])[0])
        scores,recalls=metrics(y.iloc[idx],prob)
        for cut,f,r,tr in zip(cuts,scores,recalls,np.mean(train_scores,axis=0)):
            trials.append((params,cut,f,r,tr))
            details.append([k,*params,cut,f,r,tr])
    best=max(t[2] for t in trials)
    params,cut,*_=max((t for t in trials if t[2]>=best-.005),
                       key=lambda t:(t[3],-abs(t[4]-t[2]),t[2]))
    return build(params).set_params(threshold=float(cut)).fit(X.iloc[idx],y.iloc[idx]),params

rows=[]
for k,(a,b) in enumerate(outer,1):
    m,params=search(a,k)
    row=dict(fold=k,depth=params[0],leaf=params[1],features=params[2],threshold=m.threshold)
    for name,idx in [('train',a),('val',b)]:
        pred=m.predict(X.iloc[idx])
        for metric in (f1_score,precision_score,recall_score):
            row[name+'_'+metric.__name__]=metric(y.iloc[idx],pred)
    row['gap']=row['train_f1_score']-row['val_f1_score']
    rows.append(row)
    print(row,flush=True)
result=pd.DataFrame(rows)
result.to_csv('regularized.csv',index=False)
print(result.mean(),flush=True)
candidate,params=search(np.arange(len(y)),6)
pd.DataFrame(details,columns=['fold','depth','leaf','features','threshold','f1','recall','train_f1']).to_csv('regularized_search.csv',index=False)
mlflow.set_tracking_uri(Path("mlruns").resolve().as_uri())
mlflow.set_experiment("AI4I-audit")
with mlflow.start_run(run_name="Forest - stronger regularization") as run:
    mlflow.log_params(dict(algorithm="RandomForest",depth=params[0],leaf=params[1],features=params[2],
                           threshold=candidate.threshold, trees=80,max_samples=.8,outer=5,inner=3))
    mlflow.log_metrics(result[['train_f1_score','val_f1_score','val_recall_score','val_precision_score','gap']].mean().to_dict())
    joblib.dump(dict(pipe=candidate,name="Forest - stronger regularization",run=run.info.run_id),
                "regularized.joblib",compress=3)
    for path in ['regularized.joblib','regularized.csv','regularized_search.csv','regularize.py','sensors.py']:
        mlflow.log_artifact(path)
    print(params,candidate.threshold,run.info.run_id)
