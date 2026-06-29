import pandas as pd
from attention_activation_modeling.synthetic_data import generate_synthetic, SyntheticConfig
from attention_activation_modeling.preprocessing import aggregate_timecourse, make_train_test_split
from attention_activation_modeling.dynamic_metrics import compute_dynamic_metrics, build_modeling_table


def test_synthetic_generation_and_aggregation():
    obs, feats = generate_synthetic(SyntheticConfig(n_participants=4, n_items=8, seed=42))
    assert not obs.empty
    assert {"route_a", "route_b", "baseline"}.issubset(set(obs["candidate"]))
    wide = aggregate_timecourse(obs)
    assert {"route_a", "route_b", "baseline"}.issubset(set(wide.columns))


def test_dynamic_metrics_merge():
    obs, feats = generate_synthetic(SyntheticConfig(n_participants=4, n_items=8, seed=43))
    metrics = compute_dynamic_metrics(obs)
    table = build_modeling_table(metrics, feats)
    assert "peak_contrast" in table.columns
    assert "sequence_predictability" in table.columns
    assert table["peak_contrast"].notna().all()


def test_train_test_split_has_labels():
    obs, _ = generate_synthetic(SyntheticConfig(n_participants=4, n_items=8, seed=44))
    split = make_train_test_split(obs)
    assert split["split"].isin(["train", "test"]).all()
