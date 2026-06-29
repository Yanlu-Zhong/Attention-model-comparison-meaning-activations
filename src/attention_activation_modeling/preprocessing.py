from __future__ import annotations

import pandas as pd

REQUIRED_OBS_COLUMNS = {
    "participant_id", "stimulus_id", "context", "time_ms", "candidate", "fixation_prop", "trial_id"
}


def validate_observations(df: pd.DataFrame) -> None:
    missing = REQUIRED_OBS_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"Missing required observation columns: {sorted(missing)}")
    if not df["fixation_prop"].between(0, 1).all():
        raise ValueError("fixation_prop must be between 0 and 1.")


def aggregate_timecourse(df: pd.DataFrame, group_cols=None) -> pd.DataFrame:
    """Aggregate observations into wide candidate-level trajectories."""
    validate_observations(df)
    if group_cols is None:
        group_cols = ["context", "time_ms"]
    grouped = (
        df.groupby(group_cols + ["candidate"], as_index=False)["fixation_prop"]
        .mean()
    )
    wide = grouped.pivot_table(
        index=group_cols,
        columns="candidate",
        values="fixation_prop",
        fill_value=0,
    ).reset_index()
    wide.columns.name = None
    for col in ["route_a", "route_b", "baseline"]:
        if col not in wide.columns:
            wide[col] = 0.0
    return wide.sort_values(group_cols).reset_index(drop=True)


def make_train_test_split(df: pd.DataFrame, holdout_ratio: float = 0.2, seed: int = 20260629) -> pd.DataFrame:
    """Assign trial IDs to train/test splits within context."""
    import numpy as np
    rng = np.random.default_rng(seed)
    trial_map = df[["context", "trial_id"]].drop_duplicates().copy()
    split_labels = []
    for ctx, g in trial_map.groupby("context"):
        ids = g["trial_id"].to_numpy()
        rng.shuffle(ids)
        n_test = max(1, int(round(len(ids) * holdout_ratio))) if len(ids) > 5 else 0
        test_ids = set(ids[:n_test])
        split_labels.extend((tid, "test" if tid in test_ids else "train") for tid in ids)
    split_df = pd.DataFrame(split_labels, columns=["trial_id", "split"])
    return df.merge(split_df, on="trial_id", how="left")
