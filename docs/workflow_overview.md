# Workflow overview

This repository demonstrates a six-stage workflow for attention-based meaning-activation modeling.

1. **Synthetic data generation** creates raw-style temporal observations and item features.
2. **Time-binning and normalization** convert observations into candidate-level activation trajectories.
3. **Dynamic model comparison** fits three process models: single-route, stage-shift, and parallel-competition.
4. **Robustness summaries** repeat model selection across participant-level and item-level aggregations.
5. **Dynamic outcome extraction** computes peak contrast and peak-latency contrast.
6. **ML baseline modeling** predicts dynamic activation signatures from item/context features.

The implementation is domain-general and can be adapted to behavioral experiments, human-AI interaction traces, or language-technology evaluation logs.
