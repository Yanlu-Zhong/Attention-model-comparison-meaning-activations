from __future__ import annotations

import pandas as pd


def compute_dynamic_metrics(df: pd.DataFrame, group_cols=None) -> pd.DataFrame:
    """Compute peak contrast and peak-latency contrast for two candidate routes."""
    if group_cols is None:
        group_cols = ["participant_id", "stimulus_id", "context"]
    required = set(group_cols + ["candidate", "time_ms", "fixation_prop"])
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

    route_df = df[df["candidate"].isin(["route_a", "route_b"])].copy()
    rows = []
    for keys, g in route_df.groupby(group_cols):
        key_dict = dict(zip(group_cols, keys if isinstance(keys, tuple) else (keys,)))
        route_peaks = {}
        for route in ["route_a", "route_b"]:
            rg = g[g.candidate == route]
            if rg.empty:
                continue
            idx = rg["fixation_prop"].idxmax()
            route_peaks[route] = {
                "peak": float(rg.loc[idx, "fixation_prop"]),
                "latency": float(rg.loc[idx, "time_ms"]),
            }
        if set(route_peaks) == {"route_a", "route_b"}:
            rows.append({
                **key_dict,
                "route_a_peak": route_peaks["route_a"]["peak"],
                "route_b_peak": route_peaks["route_b"]["peak"],
                "route_a_latency": route_peaks["route_a"]["latency"],
                "route_b_latency": route_peaks["route_b"]["latency"],
                "peak_contrast": route_peaks["route_a"]["peak"] - route_peaks["route_b"]["peak"],
                "peak_latency_contrast": route_peaks["route_b"]["latency"] - route_peaks["route_a"]["latency"],
            })
    return pd.DataFrame(rows)


def build_modeling_table(metrics: pd.DataFrame, features: pd.DataFrame) -> pd.DataFrame:
    return metrics.merge(features, on="stimulus_id", how="left")
