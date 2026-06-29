from __future__ import annotations

from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt


def plot_timecourse(wide: pd.DataFrame, out_path: str | Path) -> None:
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(8, 5))
    for context, g in wide.groupby("context"):
        g = g.sort_values("time_ms")
        plt.plot(g["time_ms"], g["route_a"], label=f"{context}: route A")
        plt.plot(g["time_ms"], g["route_b"], linestyle="--", label=f"{context}: route B")
    plt.xlabel("Time (ms)")
    plt.ylabel("Mean proportion")
    plt.title("Synthetic candidate trajectories by context")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(out, dpi=180)
    plt.close()


def plot_prediction_overlay(preds: pd.DataFrame, best: pd.DataFrame, out_path: str | Path) -> None:
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    keep = preds.merge(best[["context", "model"]], on=["context", "model"])
    plt.figure(figsize=(8, 5))
    for context, g in keep.groupby("context"):
        g = g.sort_values("time_ms")
        plt.plot(g["time_ms"], g["route_a_obs"], alpha=0.55, label=f"{context}: observed A")
        plt.plot(g["time_ms"], g["route_a_pred"], linestyle="--", label=f"{context}: fitted A")
    plt.xlabel("Time (ms)")
    plt.ylabel("Route A proportion")
    plt.title("Observed vs. fitted trajectory for selected models")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(out, dpi=180)
    plt.close()


def plot_feature_importance(importance: pd.DataFrame, out_path: str | Path, top_n: int = 12) -> None:
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    imp = importance.head(top_n).sort_values("importance")
    plt.figure(figsize=(7, 4))
    plt.barh(imp["feature"], imp["importance"])
    plt.xlabel("Importance")
    plt.title("ML baseline feature importance")
    plt.tight_layout()
    plt.savefig(out, dpi=180)
    plt.close()
