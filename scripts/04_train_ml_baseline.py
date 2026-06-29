import pandas as pd
from attention_activation_modeling.ml_baseline import run_ml_baseline

if __name__ == "__main__":
    table = pd.read_csv("results/tables/modeling_table.csv")
    summary, importance = run_ml_baseline(table)
    summary.to_csv("results/tables/ml_baseline_summary.csv", index=False)
    importance.to_csv("results/tables/ml_feature_importance.csv", index=False)
    print("Wrote ML baseline summary and feature importance")
