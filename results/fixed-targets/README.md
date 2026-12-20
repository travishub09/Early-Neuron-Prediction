# Holding the target layers fixed

Section 6.2 asks whether reading a later Qwen state still helps when NT has exactly the same job. All ten planners choose the twelve masks for layers 17–28. The first two layers stay dense, and layers 3–16 use local magnitude selection. The planner reading layer 2 learns to output a mask for layer 17 first. It receives no later update from the backbone.

[Paired estimates](analysis.json) · [Scores](questions.json.gz) · [Calibration and configuration](settings.json) · [Training traces](training.json) · [Weight digests](checkpoints.json)

- `d02-current` reads the layer-2 state without explicit previous-token history. `d02-history` adds that record. Depth 0 reads the token embedding. The dense and local-magnitude arms are references.
- In Table 9, accuracy is the mean over 1,319 GSM8K questions. Retention is the sum of `suffix_sum` divided by the sum of `scored_executions` and reported as a percentage in `suffix_pct`. The field `retention_pct` includes the locally selected layers too.
- The primary comparison is layer 16 minus layer 2 without history. The paired 95% interval is [5.46, 10.39] percentage points at 50.91% versus 49.94% suffix retention. With history it is [0.83, 5.31] at 49.85% versus 50.12% retention. These 2,000 question resamples condition on a single training seed.
- Training traces record the first, every hundredth and final logged observation of each stage. Weight digests identify the runs and do not contain learned weights.

See [the depth-by-training comparison](../depth-adaptation/) for the separate experiment varying adaptation.
