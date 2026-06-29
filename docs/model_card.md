# Model card

## Candidate process models

### Single-route model
A dominant candidate follows a rapid monotonic accumulation curve. It is useful as a simple baseline for tasks where one interpretation, label, or action dominates early.

### Stage-shift model
The dominant candidate changes after an estimated transition point. This captures stage-like activation patterns.

### Parallel-competition model
Two candidates accumulate in parallel, with relative dominance determined by their starting values, growth rates, and competition window. This model is useful when multiple alternatives remain simultaneously active over time.

## ML baseline

The ML baseline predicts dynamic activation outcomes from item/context features. It is included as a data-science benchmark rather than as a replacement for process-level interpretation.
