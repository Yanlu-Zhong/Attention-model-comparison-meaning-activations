import pandas as pd
from attention_activation_modeling.preprocessing import aggregate_timecourse
from attention_activation_modeling.visualization import (
    plot_timecourse,
    plot_prediction_overlay,
    plot_feature_importance,
)

if __name__ == "__main__":
    split = pd.read_csv("results/tables/timecourse_split_observations.csv")
    wide = aggregate_timecourse(split)
    plot_timecourse(wide, "results/figures/timecourse_by_context.png")
    preds = pd.read_csv("results/tables/model_prediction_grid.csv")
    best = pd.read_csv("results/tables/best_models_by_context.csv")
    plot_prediction_overlay(preds, best, "results/figures/model_prediction_overlay.png")
    importance = pd.read_csv("results/tables/ml_feature_importance.csv")
    plot_feature_importance(importance, "results/figures/ml_feature_importance.png")
    print("Wrote demo figures")
