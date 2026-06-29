import pandas as pd
from attention_activation_modeling.dynamic_metrics import compute_dynamic_metrics, build_modeling_table

if __name__ == "__main__":
    obs = pd.read_csv("data/sample/synthetic_timecourse_observations.csv")
    features = pd.read_csv("data/sample/synthetic_item_features.csv")
    metrics = compute_dynamic_metrics(obs)
    table = build_modeling_table(metrics, features)
    metrics.to_csv("results/tables/dynamic_metrics.csv", index=False)
    table.to_csv("results/tables/modeling_table.csv", index=False)
    print("Wrote dynamic metrics and modeling table")
