from pathlib import Path
import pandas as pd
from attention_activation_modeling.preprocessing import aggregate_timecourse, make_train_test_split

if __name__ == "__main__":
    obs = pd.read_csv("data/sample/synthetic_timecourse_observations.csv")
    split = make_train_test_split(obs)
    split.to_csv("results/tables/timecourse_split_observations.csv", index=False)
    wide = aggregate_timecourse(split)
    wide.to_csv("results/tables/condition_timecourse.csv", index=False)
    print("Wrote time-course split and condition-level time-course tables")
