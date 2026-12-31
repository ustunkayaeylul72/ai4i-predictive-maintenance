"""Önceki seçimin tanısal incelemesi. Test örneklerinde tahmin yapılmaz."""
import os
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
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
# Derinlik, bölme alt sınırı, yaprak alt sınırı ve özellik örneklemesi.
configs = [(8, 6, 2, "sqrt"), (10, 8, 3, .6), (12, 4, 2, "sqrt"),
           (12, 8, 3, .8), (16, 4, 2, .6), (16, 10, 4, .8),
           (10, 12, 5, 1.), (14, 6, 2, .8)]
def forest(config):
    depth, split, leaf, features = config
    m = clone(base)
    m.estimator.steps[-1][1].set_params(max_depth=depth, min_samples_split=split,
                                        min_samples_leaf=leaf, max_features=features)
    return m

def evaluate(m, train, val, fold, name):
    assert not np.intersect1d(train, val).size
    m.fit(X.iloc[train], y.iloc[train])
    row = dict(fold=fold, model=name, n=len(train), threshold=m.threshold)
    for label, idx in [("train", train), ("val", val)]:
        pred = m.predict(X.iloc[idx])
        for metric in [f1_score, precision_score, recall_score]:
            row[label+"_"+metric.__name__] = metric(y.iloc[idx], pred, zero_division=0)
    row["gap"] = row["train_f1_score"] - row["val_f1_score"]
    return row

# Tanısal kıyas: orijinal ayarlar önceden tüm geliştirme verisinde seçildi.
others = dict(Logistic=LogisticRegression(max_iter=1500), KNN=KNeighborsClassifier(weights="distance"),
              Tree=DecisionTreeClassifier(random_state=42),
              ExtraTrees=ExtraTreesClassifier(n_estimators=150, random_state=42, n_jobs=3),
              HistGB=HistGradientBoostingClassifier(max_iter=120, learning_rate=.08,
                                                    early_stopping=False, random_state=42))
rows, curves, search = [], [], []
for r in pd.read_csv("validation.csv").itertuples():
    m = clone(base)
    if r.model != "Forest":
        estimator = others[r.model].set_params(**{r.parameter:r.value})
        m.estimator.steps[-1] = ("classifier", estimator)
        m.estimator.steps[0][1].kw_args = {"extra": r.extra}
        m.threshold = r.threshold
    for k, (a,b) in enumerate(outer,1):
        row = evaluate(clone(m),a,b,k,r.model)
        rows.append(row)
        if r.model == "Forest":
            curves.append(row)
            for size in (800,1600,3200,4800):
                sub,_ = train_test_split(a,train_size=size,stratify=y.iloc[a],random_state=42+k)
                curves.append(evaluate(clone(m),sub,b,k,r.model))
    print(r.model, flush=True)
pd.DataFrame(rows).to_csv("diagnostics.csv",index=False)
curve = pd.DataFrame(curves)
curve.to_csv("learning.csv",index=False)
fig,ax=plt.subplots(figsize=(7.6,2.15))
for prefix,color,label in [("train","#126580","Eğitim"),("val","#c45527","Validasyon")]:
    s=curve.groupby("n")[prefix+"_f1_score"].agg(["mean","std"])
    ax.errorbar(s.index,s["mean"],yerr=s["std"],color=color,label=label,marker="o",capsize=3)
ax.set(xticks=s.index,xlabel="Eğitim kaydı",ylabel="F1",ylim=(.54,1.04))
ax.legend(frameon=False,ncol=2,loc="lower right")
fig.tight_layout()
fig.savefig("learning.png",dpi=160)

# Dış kat, iç ayar ve eşik seçimi sırasında görülmez.
nested=[]
for k,(a,b) in enumerate(outer,1):
    inner=StratifiedKFold(3,shuffle=True,random_state=100+k)
    choices=[]
    for config in configs:
        p=cross_val_predict(forest(config).estimator,X.iloc[a],y.iloc[a],
                            cv=inner,method="predict_proba")[:,1]
        for cut in range(5,96,5):
            score=f1_score(y.iloc[a], p>=cut/100)
            choices.append((score,config,cut/100))
            search.append([k,*config,cut/100,score])
    score,config,cut=max(choices,key=lambda r:r[0])
    model=forest(config).set_params(threshold=cut)
    result=evaluate(model,a,b,k,"regularized")
    result.update(inner_f1=score, depth=config[0],split=config[1],leaf=config[2],features=config[3])
    nested.append(result)
    print(result,flush=True)
pd.DataFrame(nested).to_csv("nested.csv",index=False)
pd.DataFrame(search,columns=["fold","depth","split","leaf","features","threshold","inner_f1"]).to_csv("inner.csv",index=False)
print(pd.DataFrame(rows+nested).groupby("model").mean(numeric_only=True).to_string())

# Bağımsız test iddiası olmadan geliştirme verisinde bir aday oluştur.
from pathlib import Path
import mlflow
full = []
for config in configs:
    inner = StratifiedKFold(3, shuffle=True, random_state=106)
    p = cross_val_predict(forest(config).estimator, X, y, cv=inner, method="predict_proba")[:,1]
    for cut in range(5,96,5):
        full.append((f1_score(y,p>=cut/100),config,cut/100))
score, config, cut = max(full,key=lambda r:r[0])
candidate = forest(config).set_params(threshold=cut).fit(X,y)
mlflow.set_tracking_uri(Path("mlruns").resolve().as_uri())
mlflow.set_experiment("AI4I-audit")
with mlflow.start_run(run_name="Forest - nested CV") as run:
    mlflow.log_params(dict(depth=config[0], min_samples_split=config[1], min_samples_leaf=config[2],
                           max_features=config[3], threshold=cut, outer=5, inner=3, seed=42))
    mlflow.log_metrics(pd.DataFrame(nested)[["train_f1_score","val_f1_score","val_precision_score",
                                            "val_recall_score","gap"]].mean().to_dict())
    joblib.dump(dict(pipe=candidate,name="Forest - nested CV",run=run.info.run_id),
                "challenger.joblib",compress=3)
    for path in ["challenger.joblib","learning.png","learning.csv","nested.csv","inner.csv",
                 "diagnostics.csv","sensors.py","audit.py"]:
        mlflow.log_artifact(path)
    print(config,cut,run.info.run_id)
