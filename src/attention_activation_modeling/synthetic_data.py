from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import numpy as np
import pandas as pd


@dataclass
class SyntheticConfig:
    n_participants: int = 36
    n_items: int = 90
    time_start: int = 0
    time_end: int = 960
    bin_size: int = 40
    seed: int = 20260629


def _sigmoid(t: np.ndarray, midpoint: float, scale: float) -> np.ndarray:
    return 1 / (1 + np.exp(-(t - midpoint) / scale))


def generate_synthetic(config: SyntheticConfig = SyntheticConfig()) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate synthetic time-series observations and item features.

    The variables are intentionally generic so the sample can be reused as a
    workflow fixture across domains.
    """
    rng = np.random.default_rng(config.seed)
    participants = [f"p_{i:03d}" for i in range(1, config.n_participants + 1)]
    items = [f"stim_{i:03d}" for i in range(1, config.n_items + 1)]
    contexts = ["context_a", "context_b", "ambiguous"]
    times = np.arange(config.time_start, config.time_end + 1, config.bin_size)

    item_features = pd.DataFrame({
        "stimulus_id": items,
        "semantic_mapping": rng.normal(0, 1, config.n_items),
        "sequence_predictability": rng.normal(0, 1, config.n_items),
        "usage_frequency": rng.normal(0, 1, config.n_items),
        "affective_activation": rng.normal(0, 1, config.n_items),
        "contextual_support": rng.normal(0, 1, config.n_items),
        "visual_control": rng.normal(0, 1, config.n_items),
    })

    rows = []
    for pid in participants:
        participant_bias = rng.normal(0, 0.04)
        sampled_items = rng.choice(items, size=min(45, len(items)), replace=False)
        for item in sampled_items:
            feats = item_features.loc[item_features.stimulus_id == item].iloc[0]
            for ctx in contexts:
                if rng.random() < 0.55:  # sparse crossed design
                    continue
                trial_id = f"{pid}_{item}_{ctx}"
                ctx_sign = 1 if ctx == "context_a" else -1 if ctx == "context_b" else 0
                base_mid = 430 + rng.normal(0, 35)
                scale = 80 + 15 * rng.random()
                route_a_drive = (
                    0.52 + 0.12 * ctx_sign + 0.04 * feats.sequence_predictability
                    + 0.03 * feats.semantic_mapping - 0.02 * feats.affective_activation
                    + participant_bias
                )
                route_b_drive = (
                    0.52 - 0.12 * ctx_sign - 0.02 * feats.sequence_predictability
                    + 0.02 * feats.visual_control + 0.01 * feats.affective_activation
                    - participant_bias
                )
                a_curve = 0.08 + route_a_drive * _sigmoid(times, base_mid, scale)
                b_curve = 0.08 + route_b_drive * _sigmoid(times, base_mid + rng.normal(15, 25), scale * 1.05)
                baseline_curve = np.clip(0.25 - 0.08 * _sigmoid(times, base_mid, 90), 0.04, 0.35)
                noise = rng.normal(0, 0.025, size=(3, len(times)))
                curves = np.vstack([a_curve, b_curve, baseline_curve]) + noise
                curves = np.clip(curves, 0.001, None)
                curves = curves / curves.sum(axis=0, keepdims=True)
                for candidate, values in zip(["route_a", "route_b", "baseline"], curves):
                    for t, val in zip(times, values):
                        rows.append({
                            "participant_id": pid,
                            "stimulus_id": item,
                            "context": ctx,
                            "time_ms": int(t),
                            "candidate": candidate,
                            "fixation_prop": float(val),
                            "trial_id": trial_id,
                        })
    observations = pd.DataFrame(rows)
    return observations, item_features


def write_synthetic_data(out_dir: str | Path) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    obs, feats = generate_synthetic()
    obs.to_csv(out / "synthetic_timecourse_observations.csv", index=False)
    feats.to_csv(out / "synthetic_item_features.csv", index=False)
