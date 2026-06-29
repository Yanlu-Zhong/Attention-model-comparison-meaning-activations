from __future__ import annotations

import json
import numpy as np
import pandas as pd
from .preprocessing import aggregate_timecourse
from .process_models import fit_model, predict, MODEL_SPECS


def evaluate_predictions(y_true, y_pred) -> dict:
    resid = y_true - y_pred
    mse = float(np.mean(resid ** 2))
    rmse = float(np.sqrt(mse))
    ss_res = float(np.sum(resid ** 2))
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
    r2 = float(1 - ss_res / ss_tot) if ss_tot > 0 else 0.0
    return {"test_MSE": mse, "test_RMSE": rmse, "test_R2": r2}


def compare_models(split_df: pd.DataFrame, n_starts: int = 20) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    pred_rows = []
    for context in sorted(split_df["context"].unique()):
        train = aggregate_timecourse(split_df[(split_df.context == context) & (split_df.split == "train")])
        test = aggregate_timecourse(split_df[(split_df.context == context) & (split_df.split == "test")])
        if test.empty:
            test = train.copy()
        t_train = train["time_ms"].to_numpy(float)
        y_train = train[["route_a", "route_b"]].to_numpy(float)
        t_test = test["time_ms"].to_numpy(float)
        y_test = test[["route_a", "route_b"]].to_numpy(float)
        for model_name in MODEL_SPECS:
            fit = fit_model(model_name, t_train, y_train, n_starts=n_starts)
            pred = predict(model_name, t_test, fit["params"])
            metrics = evaluate_predictions(y_test, pred)
            row = {
                "context": context,
                "model": model_name,
                "RSS": fit["RSS"],
                "AIC": fit["AIC"],
                "AICc": fit["AICc"],
                "BIC": fit["BIC"],
                "theory_valid": fit["theory_valid"],
                "degenerate": fit["degenerate"],
                "params_json": json.dumps([float(x) for x in fit["params"]]),
            }
            row.update(metrics)
            rows.append(row)
            for i, tt in enumerate(t_test):
                pred_rows.append({
                    "context": context,
                    "model": model_name,
                    "time_ms": tt,
                    "route_a_pred": pred[i, 0],
                    "route_b_pred": pred[i, 1],
                    "route_a_obs": y_test[i, 0],
                    "route_b_obs": y_test[i, 1],
                })
    out = pd.DataFrame(rows)
    out["acceptable"] = out["theory_valid"] & ~out["degenerate"]
    out["rank_AICc"] = out.groupby("context")["AICc"].rank(method="dense")
    out["rank_test_MSE"] = out.groupby("context")["test_MSE"].rank(method="dense")
    return out, pd.DataFrame(pred_rows)


def select_best_models(comparison: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for context, g in comparison.groupby("context"):
        candidates = g[g["acceptable"]].copy()
        if candidates.empty:
            candidates = g.copy()
        best = candidates.sort_values(["AICc", "test_MSE"]).iloc[0]
        rows.append(best)
    return pd.DataFrame(rows).reset_index(drop=True)
