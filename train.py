"""AI4I – tek komutla eğitim, deney kaydı, test ve kayma analizi."""
import os
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
from pathlib import Path
import hashlib
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import mlflow
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler, FunctionTransformer
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_predict, FixedThresholdClassifier
from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score, average_precision_score
from sensors import features, fields

seed = 42
file = Path("ai4i2020.csv")
digest = hashlib.sha256(file.read_bytes()).hexdigest()
assert digest == "dc6630cd9b1f0f853922fad78a1b6436570d3f1ec863f1dd5c4340ac56bc8a8e"
df = pd.read_csv(file)
y = df["Machine failure"]
X = df[fields]
print(df.shape, df.isna().sum(), y.value_counts(), "Tekrar", df.duplicated().sum())
assert not df.isna().any().any() and set(X.Type) == set("LMH")
x, test, t, truth = train_test_split(X, y, test_size=.2, stratify=y, random_state=seed)
assert x.index.intersection(test.index).empty
x.describe().to_csv("training_stats.csv")
folds = StratifiedKFold(5, shuffle=True, random_state=seed)
models = {
    "Logistic": (LogisticRegression(max_iter=1500), "C", [.1, 10]),
    "KNN": (KNeighborsClassifier(weights="distance"), "n_neighbors", [5, 15]),
    "Tree": (DecisionTreeClassifier(random_state=seed), "min_samples_leaf", [3, 12]),
    "Forest": (RandomForestClassifier(n_estimators=150, random_state=seed, n_jobs=3), "min_samples_leaf", [1, 4]),
    "ExtraTrees": (ExtraTreesClassifier(n_estimators=150, random_state=seed, n_jobs=3), "min_samples_leaf", [1, 3]),
    "HistGB": (HistGradientBoostingClassifier(max_iter=120, learning_rate=.08, early_stopping=False, random_state=seed), "max_leaf_nodes", [9, 25])
}

def scores(actual, prob, threshold):
    prediction = prob >= threshold
    tn, fp, fn, tp = confusion_matrix(actual, prediction).ravel()
    return dict(precision=precision_score(actual, prediction, zero_division=0),
                recall=recall_score(actual, prediction), f1=f1_score(actual, prediction),
                tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp))

def rank(row):
    return row["f1"], row["recall"], row["ap"]

mlflow.set_tracking_uri(Path("mlruns").resolve().as_uri())
mlflow.set_experiment("AI4I")
grid, results, fitted = [], [], {}
for name, (model, key, values) in models.items():
    for extra in [False, True]:
        prep = ColumnTransformer([("type", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["Type"])],
                                 remainder=StandardScaler())
        pipe = make_pipeline(FunctionTransformer(features, kw_args={"extra": extra}), prep, clone(model))
        candidates = []
        for value in values:
            pipe.steps[-1][1].set_params(**{key: value})
            # Her satırın skoru o satırı görmeyen modelden gelir.
            p = cross_val_predict(pipe, x, t, cv=folds, method="predict_proba")[:, 1]
            ap = average_precision_score(t, p)
            for cut in range(5, 96, 5):
                candidates.append(dict(model=name, extra=extra, parameter=key, value=value,
                                       threshold=cut/100, ap=ap, **scores(t, p, cut/100)))
        grid.extend(candidates)
        best = max(candidates, key=rank)
        print(best, flush=True)
        if not extra:
            continue
        # Ham ve genişletilmiş sürümlerin kazananını tüm eğitim setine uydur.
        winner = max([r for r in grid if r["model"] == name], key=rank)
        pipe.steps[0][1].kw_args = {"extra": winner["extra"]}
        pipe.steps[-1][1].set_params(**{key: winner["value"]})
        fitted[name] = FixedThresholdClassifier(pipe, threshold=winner["threshold"],
                                               response_method="predict_proba").fit(x, t)
        results.append(winner)

pd.DataFrame(grid).to_csv("grid.csv", index=False)
results.sort(key=rank, reverse=True)
for i, row in enumerate(results):
    name = row["model"]
    run_name = ("WIN - " if i == 0 else "") + name + (" + FE" if row["extra"] else " raw")
    with mlflow.start_run(run_name=run_name) as run:
        mlflow.log_params(dict(algorithm=name, features=row["extra"], threshold=row["threshold"],
                               seed=seed, folds=5, sha256=digest, **{row["parameter"]:row["value"]}))
        mlflow.log_metrics({k:row[k] for k in ["precision","recall","f1","ap","tn","fp","fn","tp"]})
        mlflow.set_tag("selected", str(i == 0))
        joblib.dump(dict(pipe=fitted[name], name=run_name, run=run.info.run_id), "candidate.joblib", compress=3)
        for artifact in ["candidate.joblib", "sensors.py", "train.py", "grid.csv"]:
            mlflow.log_artifact(artifact)
        row["run"] = run.info.run_id
        if i == 0:
            Path("candidate.joblib").replace("model.joblib")
Path("candidate.joblib").unlink(missing_ok=True)
pd.DataFrame(results).to_csv("validation.csv", index=False)

# Test yalnızca seçim bittikten sonra açılır.
saved = joblib.load("model.joblib")["pipe"]
probs = saved.predict_proba(test)[:, 1]
final = scores(truth, probs, saved.threshold)
assert np.array_equal(saved.predict(test), probs >= saved.threshold)
print(final)
pd.DataFrame([final]).to_csv("test.csv", index=False)
shifted = test.copy()
air = fields[1]
shifted[air] += 3
fig, ax = plt.subplots(figsize=(8, 2.6))
rows = []
for label, sample, color in [("Test",test,"#126580"), ("+3 K",shifted,"#d26032")]:
    a = sample[air]
    ax.hist(a, bins=np.arange(294,310,.5), color=color, label=label, alpha=.69)
    rows.append(dict(data=label, mean=a.mean(), sd=a.std(), alarms=saved.predict(sample).sum(),
                     risk=saved.predict(sample).mean()))
ax.set(xlabel="Hava sıcaklığı (K)", ylabel="Kayıt sayısı")
ax.legend(frameon=False)
fig.tight_layout()
fig.savefig("drift.png", dpi=180)
print(rows)
pd.DataFrame(rows).to_csv("drift.csv",index=False)
