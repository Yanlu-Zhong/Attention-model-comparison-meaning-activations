import pandas as pd
from attention_activation_modeling.model_comparison import compare_models, select_best_models

if __name__ == "__main__":
    split = pd.read_csv("results/tables/timecourse_split_observations.csv")
    comp, preds = compare_models(split, n_starts=12)
    best = select_best_models(comp)
    comp.to_csv("results/tables/model_comparison_by_context.csv", index=False)
    preds.to_csv("results/tables/model_prediction_grid.csv", index=False)
    best.to_csv("results/tables/best_models_by_context.csv", index=False)
    print("Wrote model-comparison outputs")
