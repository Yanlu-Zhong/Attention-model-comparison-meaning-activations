from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.metrics import make_scorer, mean_squared_error

FEATURE_COLUMNS = [
    "context", "semantic_mapping", "sequence_predictability", "usage_frequency",
    "affective_activation", "contextual_support", "visual_control"
]


def _preprocessor(X: pd.DataFrame):
    categorical = ["context"]
    numeric = [c for c in FEATURE_COLUMNS if c not in categorical]
    return ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
        ("num", StandardScaler(), numeric),
    ])


def run_ml_baseline(table: pd.DataFrame, target: str = "peak_contrast") -> tuple[pd.DataFrame, pd.DataFrame]:
    df = table.dropna(subset=FEATURE_COLUMNS + [target]).copy()
    X = df[FEATURE_COLUMNS]
    y = df[target].astype(float)
    reg = Pipeline([
        ("prep", _preprocessor(X)),
        ("model", RandomForestRegressor(n_estimators=100, random_state=20260629, min_samples_leaf=3)),
    ])
    cv = KFold(n_splits=5, shuffle=True, random_state=20260629)
    rmse_scores = -cross_val_score(
        reg, X, y, cv=cv, scoring=make_scorer(lambda yt, yp: -np.sqrt(mean_squared_error(yt, yp)))
    )
    r2_scores = cross_val_score(reg, X, y, cv=cv, scoring="r2")

    y_class = (y > 0).astype(int)
    clf = Pipeline([
        ("prep", _preprocessor(X)),
        ("model", RandomForestClassifier(n_estimators=100, random_state=20260629, min_samples_leaf=3)),
    ])
    if y_class.nunique() > 1:
        cv_cls = StratifiedKFold(n_splits=5, shuffle=True, random_state=20260629)
        acc_scores = cross_val_score(clf, X, y_class, cv=cv_cls, scoring="accuracy")
    else:
        acc_scores = np.array([np.nan])

    reg.fit(X, y)
    model = reg.named_steps["model"]
    prep = reg.named_steps["prep"]
    names = prep.get_feature_names_out()
    importance = pd.DataFrame({
        "feature": names,
        "importance": model.feature_importances_,
    }).sort_values("importance", ascending=False)

    summary = pd.DataFrame([
        {"metric": "regression_rmse_mean", "value": float(np.mean(rmse_scores))},
        {"metric": "regression_rmse_sd", "value": float(np.std(rmse_scores))},
        {"metric": "regression_r2_mean", "value": float(np.mean(r2_scores))},
        {"metric": "classification_accuracy_mean", "value": float(np.nanmean(acc_scores))},
    ])
    return summary, importance
