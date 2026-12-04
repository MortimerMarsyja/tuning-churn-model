"""Hyperparameter tuning of a churn classifier (RandomizedSearchCV -> GridSearchCV).

Stages (each saves its output in results/ so later stages never re-evaluate anything):
    python tuning.py prepare   # clean, split, save train/test
    python tuning.py baseline  # default pipeline, 1st (of 2) test evaluations
    python tuning.py random    # RandomizedSearchCV on train only
    python tuning.py grid      # GridSearchCV on train only (refit callable = stability rule)
    python tuning.py final     # 2nd and last test evaluation
    python tuning.py all
"""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (confusion_matrix, f1_score, fbeta_score, make_scorer,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

SEED = 42
ROOT = Path(__file__).parent
RAW = ROOT / "raw" / "data.json"  # CSV content despite the extension
OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)

TARGET = "Churn"
POSITIVE = 1  # churner (Churn == "Yes")
ID_COLS = ["customerID"]  # identifier: no predictive meaning, would let trees memorize customers
NUM = ["tenure", "MonthlyCharges", "TotalCharges"]

# Business priority (not stated in the repo -> explicit assumption, see report):
# a missed churner (FN) is worse than a wasted retention offer (FP) -> F2 on the churn class.
SCORING = make_scorer(fbeta_score, beta=2, pos_label=POSITIVE, average="binary")
CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

RANDOM_SPACE = {
    "classifier__n_estimators": [100, 200, 300, 500, 800],
    "classifier__max_depth": [None, 4, 6, 8, 12, 16, 24],
    "classifier__min_samples_leaf": [1, 2, 3, 5, 8, 12, 20],
    "classifier__min_samples_split": [2, 5, 10, 20],
    "classifier__max_features": ["sqrt", "log2", 0.2, 0.35, 0.5],
    "classifier__class_weight": [None, "balanced", "balanced_subsample"],
    "classifier__criterion": ["gini", "entropy"],
}
N_ITER = 60

# Grid narrowed around the random-search winners (see tuning_report.md); filled after inspecting them.
GRID = {
    # random search: unweighted classes score ~0.51 vs ~0.69 mean with class_weight -> drop None
    "classifier__class_weight": ["balanced", "balanced_subsample"],
    # shallow trees dominate the top-12 (depth 4-6, best depth-8 mean group) -> 4/6/8, drop None/12+
    "classifier__max_depth": [4, 6, 8],
    # top candidates span leaf 2-20 with no clear trend -> 3/5/12
    "classifier__min_samples_leaf": [3, 5, 12],
    # n_estimators 300-800 all competitive; max_features sqrt vs 0.5 bracket the top results
    "classifier__n_estimators": [300, 800],
    "classifier__max_features": ["sqrt", 0.5],
    # criterion and min_samples_split showed no effect -> fixed (gini, 2)
    "classifier__criterion": ["gini"],
}


def build_pipeline():
    cat_pre = Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                        ("ohe", OneHotEncoder(handle_unknown="ignore"))])
    num_pre = Pipeline([("imp", SimpleImputer(strategy="median"))])  # no scaling: trees
    return Pipeline([
        ("prep", ColumnTransformer([("num", num_pre, NUM), ("cat", cat_pre, CAT_SELECTOR)])),
        ("classifier", RandomForestClassifier(random_state=SEED, n_jobs=1)),  # n_jobs=-1 lives in the search
    ])


def _cat_selector(X):
    return [c for c in X.columns if c not in NUM]


CAT_SELECTOR = _cat_selector


def prepare():
    df = pd.read_csv(RAW, na_values=["", " "], skipinitialspace=True)
    df = df.map(lambda v: v.strip() if isinstance(v, str) else v).replace("", np.nan)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")  # blanks (tenure 0) -> NaN
    n_raw = len(df)
    df = df.dropna(subset=[TARGET])
    df[TARGET] = df[TARGET].map({"Yes": 1, "No": 0})
    assert df[TARGET].notna().all()
    assert not df[ID_COLS[0]].duplicated().any()  # one row per customer -> independent observations
    X, y = df.drop(columns=[TARGET] + ID_COLS), df[TARGET].astype(int)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
    X_tr.assign(**{TARGET: y_tr}).to_csv(OUT / "train.csv")
    X_te.assign(**{TARGET: y_te}).to_csv(OUT / "test.csv")
    info = {"rows_raw": n_raw, "rows_unlabeled_dropped": n_raw - len(df), "n_train": len(X_tr), "n_test": len(X_te),
            "train_churn_rate": float(y_tr.mean()), "test_churn_rate": float(y_te.mean()),
            "missing_TotalCharges": int(df["TotalCharges"].isna().sum()),
            "duplicate_feature_rows": int(X.duplicated().sum()), "seed": SEED}
    (OUT / "split_info.json").write_text(json.dumps(info, indent=2))
    print(info)


def load(name):
    d = pd.read_csv(OUT / f"{name}.csv", index_col=0)
    return d.drop(columns=TARGET), d[TARGET]


def evaluate_on_test(label, model):
    """The ONLY place that touches the test set. Persists predictions/metrics; refuses a 3rd call."""
    path = OUT / "test_evaluations.json"
    store = json.loads(path.read_text()) if path.exists() else {}
    assert label not in store and len(store) < 2, "test set may be evaluated only twice (baseline + final)"
    X_te, y_te = load("test")
    pred, proba = model.predict(X_te), model.predict_proba(X_te)[:, 1]
    tn, fp, fn, tp = confusion_matrix(y_te, pred, labels=[0, 1]).ravel()
    store[label] = {
        "f2": fbeta_score(y_te, pred, beta=2, pos_label=POSITIVE), "recall": recall_score(y_te, pred),
        "precision": precision_score(y_te, pred, zero_division=0), "f1": f1_score(y_te, pred),
        "roc_auc": roc_auc_score(y_te, proba), "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "params": {k: v for k, v in model.get_params().items() if k.startswith("classifier__")},
    }
    path.write_text(json.dumps(store, indent=2, default=str))
    pd.DataFrame({"y_true": y_te, "y_pred": pred, "proba": proba}).to_csv(OUT / f"test_predictions_{label}.csv")
    print(label, {k: round(v, 4) for k, v in store[label].items() if isinstance(v, float)})


def save_cv(search, name):
    r = pd.DataFrame(search.cv_results_)
    r.to_csv(OUT / f"{name}_cv_results.csv", index=False)
    cfg = {"scoring": "F2 (beta=2), pos_label=1, average=binary", "cv": "StratifiedKFold(5, shuffle, seed 42)",
           "refit": True, "best_params": search.best_params_, "best_score": float(r.loc[search.best_index_, "mean_test_score"]), "n_candidates": len(r)}
    return r, cfg


def baseline():
    X_tr, y_tr = load("train")
    model = build_pipeline().fit(X_tr, y_tr)
    evaluate_on_test("baseline", model)


def random_search():
    X_tr, y_tr = load("train")
    s = RandomizedSearchCV(build_pipeline(), RANDOM_SPACE, n_iter=N_ITER, scoring=SCORING, cv=CV, n_jobs=-1,
                           random_state=SEED, refit=True, return_train_score=False)
    s.fit(X_tr, y_tr)
    _, cfg = save_cv(s, "random")
    cfg.update(search="RandomizedSearchCV", n_iter=N_ITER, space=RANDOM_SPACE)
    (OUT / "random_config.json").write_text(json.dumps(cfg, indent=2, default=str))
    print(cfg["best_params"], round(cfg["best_score"], 4))


def stability_refit(cv_results):
    """One-standard-deviation rule: among candidates whose mean F2 is within one std (of the best
    candidate) of the best mean, pick the one with the lowest fold std; ties -> best mean."""
    r = pd.DataFrame(cv_results)
    best = r.loc[r["mean_test_score"].idxmax()]
    ok = r[r["mean_test_score"] >= best["mean_test_score"] - best["std_test_score"]]
    return int(ok.sort_values(["std_test_score", "mean_test_score"], ascending=[True, False]).index[0])


def grid_search():
    X_tr, y_tr = load("train")
    s = GridSearchCV(build_pipeline(), GRID, scoring=SCORING, cv=CV, n_jobs=-1, refit=stability_refit)
    s.fit(X_tr, y_tr)
    joblib.dump(s.best_estimator_, OUT / "final_model.joblib")  # already refit on full train by the search
    _, cfg = save_cv(s, "grid")
    cfg.update(search="GridSearchCV", grid=GRID, refit="stability_refit (1-std rule)", best_index=int(s.best_index_),
               best_mean=float(s.cv_results_["mean_test_score"][s.best_index_]),
               best_std=float(s.cv_results_["std_test_score"][s.best_index_]))
    (OUT / "grid_config.json").write_text(json.dumps(cfg, indent=2, default=str))
    print(cfg["best_params"], cfg["best_mean"], cfg["best_std"])


def final():
    evaluate_on_test("final", joblib.load(OUT / "final_model.joblib"))


STAGES = {"prepare": prepare, "baseline": baseline, "random": random_search, "grid": grid_search, "final": final}

if __name__ == "__main__":
    arg = sys.argv[1] if len(sys.argv) > 1 else "all"
    if arg == "all":
        (OUT / "test_evaluations.json").unlink(missing_ok=True)  # fresh run = fresh 2-evaluation budget
    for st in (STAGES if arg == "all" else [arg]):
        STAGES[st]()
