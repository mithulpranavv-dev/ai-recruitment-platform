from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .features import FEATURE_NAMES, feature_matrix
from .synthetic import make_candidates, make_jobs

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "hiring_model.joblib"


def build_training_set(n_candidates=600, n_jobs=40, seed=7):
    rng = np.random.default_rng(seed)
    candidates = make_candidates(n_candidates, seed=seed)
    jobs = make_jobs(n_jobs, seed=seed + 1)
    frames, labels = [], []
    for _, job in jobs.iterrows():
        sample = candidates.sample(150, random_state=int(rng.integers(0, 10**6)))
        x = feature_matrix(sample, job)
        signal = (
            3.2 * x["skill_match"]
            + 0.12 * x["experience_gap"].clip(-4, 6)
            + 0.45 * x["education_gap"].clip(-1, 2)
            + 0.08 * x["projects"]
            + 0.1 * x["certifications"]
            + 1.8 * x["assessment"]
            - 2.8
        )
        prob = 1 / (1 + np.exp(-signal))
        frames.append(x)
        labels.append(pd.Series(rng.random(len(x)) < prob, index=x.index, dtype=int))
    return pd.concat(frames, ignore_index=True), pd.concat(labels, ignore_index=True)


def train(save=True):
    x, y = build_training_set()
    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.25, random_state=3, stratify=y)
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    model.fit(x_train, y_train)
    proba = model.predict_proba(x_test)[:, 1]
    metrics = {
        "accuracy": float(accuracy_score(y_test, proba >= 0.5)),
        "roc_auc": float(roc_auc_score(y_test, proba)),
        "train_rows": int(len(x_train)),
        "test_rows": int(len(x_test)),
    }
    if save:
        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, MODEL_PATH)
    return model, metrics


def load_or_train():
    if MODEL_PATH.exists():
        return joblib.load(MODEL_PATH)
    model, _ = train(save=True)
    return model


def explain(model):
    coefs = model.named_steps["logisticregression"].coef_[0]
    return pd.Series(coefs, index=FEATURE_NAMES).sort_values(ascending=False)
