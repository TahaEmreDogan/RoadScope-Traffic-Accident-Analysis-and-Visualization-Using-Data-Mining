import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.algorithms.trees import TeachingTree
from src.evaluation.metrics import CLASS_NAMES, evaluate
from src.preprocessing.data import CATEGORICAL, FEATURES, LABELS, ROOT, feature_labels

NAMES = ["ID3", "C4.5", "Gini", "Twoing", "KNN", "Random Forest", "XGBoost"]
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"


def preprocessing():
    return ColumnTransformer([
        ("categories", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
        ("speed", Pipeline([("impute", SimpleImputer(strategy="median")),
                            ("scale", StandardScaler())]), ["speed_limit"]),
    ])


def make_model(name, params=None):
    params = params or {}
    if name in ("ID3", "C4.5", "Twoing"):
        return TeachingTree(name, max_depth=params.get("max_depth", 5), min_leaf=params.get("min_leaf", 40))
    if name == "Gini":
        from sklearn.tree import DecisionTreeClassifier
        estimator = DecisionTreeClassifier(criterion="gini", max_depth=params.get("max_depth", 7),
                                           min_samples_leaf=params.get("min_leaf", 40), random_state=42)
    elif name == "KNN":
        estimator = KNeighborsClassifier(n_neighbors=params.get("n_neighbors", 15), weights="distance",
                                        metric=params.get("metric", "minkowski"), n_jobs=2)
    elif name == "Random Forest":
        estimator = RandomForestClassifier(n_estimators=params.get("n_estimators", 100),
                                           max_depth=params.get("max_depth", 12), min_samples_leaf=8,
                                           class_weight="balanced_subsample", n_jobs=2, random_state=42)
    elif name == "XGBoost":
        from xgboost import XGBClassifier
        estimator = XGBClassifier(n_estimators=params.get("n_estimators", 100),
                                  max_depth=params.get("max_depth", 4), learning_rate=params.get("learning_rate", 0.08),
                                  objective="multi:softprob", num_class=3, eval_metric="mlogloss",
                                  tree_method="hist", n_jobs=2, random_state=42)
    else:
        raise ValueError(name)
    return Pipeline([("preprocess", preprocessing()), ("model", estimator)])


def split_data(df, train_limit=12000, test_limit=4000):
    dates = df.date.sort_values()
    if len(dates) < 30:
        raise ValueError("Eğitim için en az 30 geçerli kayıt gerekli.")
    cutoff = dates.iloc[int(len(dates) * .8)].normalize()
    train, test = df[df.date < cutoff], df[df.date >= cutoff]
    if train.empty or test.empty:
        raise ValueError("Tarih bazlı ayrım için en az iki farklı gün gerekli.")
    def sample(frame, limit):
        return frame.sample(n=min(limit, len(frame)), random_state=42) if limit else frame
    return sample(train, train_limit), sample(test, test_limit), cutoff


def train_models(df, names=NAMES, train_limit=12000, test_limit=4000, save=True, progress=None, retain=False):
    train, test, cutoff = split_data(df, train_limit, test_limit)
    X, Xt = feature_labels(train), feature_labels(test)
    y = train.collision_severity.astype(int).to_numpy() - 1
    yt = test.collision_severity.astype(int).to_numpy() - 1
    if set(y) != {0, 1, 2}:
        raise ValueError("Eğitim örnekleminde üç şiddet sınıfı da bulunmalı.")
    results = {"split": {"cutoff": str(cutoff.date()), "train": len(train), "test": len(test),
                         "train_classes": np.bincount(y, minlength=3).tolist(),
                         "test_classes": np.bincount(yt, minlength=3).tolist(),
                         "train_limit": train_limit, "test_limit": test_limit}, "models": {}}
    if save:
        MODEL_DIR.mkdir(exist_ok=True)
        REPORT_DIR.mkdir(exist_ok=True)
    fitted = {}
    for i, name in enumerate(names):
        model = make_model(name)
        start = time.perf_counter()
        model.fit(X, y)
        if retain:
            fitted[name] = model
        fit_seconds = time.perf_counter() - start
        start = time.perf_counter()
        pred = model.predict(Xt)
        predict_seconds = time.perf_counter() - start
        metrics = evaluate(yt, pred)
        metrics.update(fit_seconds=fit_seconds, predict_seconds=predict_seconds)
        results["models"][name] = metrics
        if save:
            joblib.dump(model, MODEL_DIR / (name.replace(" ", "_") + ".joblib"), compress=3)
        if progress:
            progress(i + 1, len(names), name)
    if save:
        (REPORT_DIR / "comparison.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
        rows = [{"algorithm": n, **{k: v for k, v in m.items() if k not in ("classes", "confusion_matrix")}}
                for n, m in results["models"].items()]
        pd.DataFrame(rows).to_csv(REPORT_DIR / "comparison.csv", index=False, encoding="utf-8-sig")
    return (results, fitted) if retain else results


def load_model(name):
    return joblib.load(MODEL_DIR / (name.replace(" ", "_") + ".joblib"))
