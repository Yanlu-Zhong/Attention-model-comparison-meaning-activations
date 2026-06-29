from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares


def _sigmoid(t, midpoint, scale):
    return 1 / (1 + np.exp(-(t - midpoint) / np.maximum(scale, 1e-3)))


def single_route(t, base, amp, midpoint, scale, gap):
    a = base + amp * _sigmoid(t, midpoint, scale)
    b = base + (amp - gap) * _sigmoid(t, midpoint + 60, scale * 1.2)
    return np.vstack([a, b]).T


def stage_shift(t, base, amp1, amp2, shift, scale1, scale2):
    early = _sigmoid(t, shift - 120, scale1)
    late = _sigmoid(t, shift, scale2)
    a = base + amp1 * early + amp2 * late
    b = base + amp1 * early - 0.5 * amp2 * late
    return np.vstack([a, b]).T


def parallel_competition(t, base_a, base_b, amp_a, amp_b, mid_a, mid_b, scale_a, scale_b):
    a = base_a + amp_a * _sigmoid(t, mid_a, scale_a)
    b = base_b + amp_b * _sigmoid(t, mid_b, scale_b)
    return np.vstack([a, b]).T


MODEL_SPECS = {
    "single_route": {
        "func": single_route,
        "bounds": ([0.0, 0.0, 120.0, 20.0, -1.0], [0.6, 1.5, 900.0, 300.0, 1.0]),
        "n_params": 5,
    },
    "stage_shift": {
        "func": stage_shift,
        "bounds": ([0.0, -1.0, -1.0, 120.0, 20.0, 20.0], [0.6, 1.5, 1.5, 900.0, 300.0, 300.0]),
        "n_params": 6,
    },
    "parallel_competition": {
        "func": parallel_competition,
        "bounds": ([0.0, 0.0, -1.0, -1.0, 120.0, 120.0, 20.0, 20.0], [0.6, 0.6, 1.5, 1.5, 900.0, 900.0, 300.0, 300.0]),
        "n_params": 8,
    },
}


def _rss(y, pred):
    return float(np.sum((y - pred) ** 2))


def information_criteria(rss: float, n: int, k: int) -> dict:
    rss = max(rss, 1e-12)
    aic = n * np.log(rss / n) + 2 * k
    aicc = aic + (2 * k * (k + 1)) / max(n - k - 1, 1)
    bic = n * np.log(rss / n) + k * np.log(max(n, 2))
    return {"AIC": float(aic), "AICc": float(aicc), "BIC": float(bic)}


def fit_model(model_name: str, t, y, n_starts: int = 20, seed: int = 20260629) -> dict:
    spec = MODEL_SPECS[model_name]
    lower, upper = [np.asarray(x, dtype=float) for x in spec["bounds"]]
    rng = np.random.default_rng(seed)
    best = None

    def residual(params):
        return (spec["func"](t, *params) - y).ravel()

    for _ in range(n_starts):
        x0 = lower + rng.random(len(lower)) * (upper - lower)
        res = least_squares(residual, x0=x0, bounds=(lower, upper), max_nfev=5000)
        rss = _rss(y, spec["func"](t, *res.x))
        if best is None or rss < best["RSS"]:
            best = {"model": model_name, "params": res.x, "RSS": rss, "converged": bool(res.success)}
    n = y.size
    best.update(information_criteria(best["RSS"], n=n, k=spec["n_params"]))
    best["theory_valid"] = bool(_theory_valid(model_name, t, spec["func"](t, *best["params"])))
    best["degenerate"] = bool(_degenerate(model_name, best["params"], lower, upper))
    return best


def predict(model_name: str, t, params):
    return MODEL_SPECS[model_name]["func"](t, *np.asarray(params, dtype=float))


def _theory_valid(model_name: str, t, pred) -> bool:
    # lightweight checks that trajectories are finite and show some dynamic movement
    if not np.isfinite(pred).all():
        return False
    movement = np.max(pred, axis=0) - np.min(pred, axis=0)
    if np.any(movement < 0.02):
        return False
    if model_name == "stage_shift":
        diff = np.diff(pred[:, 0] - pred[:, 1])
        return bool(np.any(np.abs(diff) > 0.005))
    return True


def _degenerate(model_name: str, params, lower, upper) -> bool:
    params = np.asarray(params)
    near_lower = np.isclose(params, lower, atol=1e-3).sum()
    near_upper = np.isclose(params, upper, atol=1e-3).sum()
    if near_lower + near_upper >= max(2, len(params) // 2):
        return True
    if model_name == "parallel_competition":
        # if both routes are nearly identical, the competitive interpretation is weak
        return bool(abs(params[2] - params[3]) < 0.01 and abs(params[4] - params[5]) < 5)
    return False
