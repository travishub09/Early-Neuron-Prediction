# Method snapshots

The directories preserve the scientific routines used in the archived experiments. The [verification entry point](../verify.py) reads saved records and can be run independently of these GPU training scripts.

- [original](original/) contains historical planner training and evaluation code.
- [qwen-depth](qwen-depth/) implements the Qwen commit-depth and previous-path conditions.
- [math-adaptation](math-adaptation/) contains the adaptation and evaluation routines used for the equal-token controls.
- [observed-magnitude](observed-magnitude/) contains the GSM8K reference that selects neurons from their observed activation magnitudes.
- [historical_task](historical_task/) preserves the historical answer-scoring and generation routines used in the reference evaluation.

The snapshots retain the original imports and filesystem conventions. Running the original GPU jobs requires the associated training environment, prepared data, model revision, planner weights and calibration tensors. See the [weight inventory](../checkpoints/README.md) for availability.

## Revised experiments

- [Target layers](target-layers/) contains the changed planner configuration, training, routing and decoding routines for Sections 6.2 and 7.4. The planner uses a readout depth distinct from the first planned layer in the fixed-target condition. [Evaluation](target-layers/evaluation.py) includes the suffix accounting and calibration code.
- [Transfer](transfer.py) records how the transfer arms select cutoffs and score held-out prompts. [Grading](../results/transfer/grade.py) includes the symbolic fallback. Regrading requires the original outputs and Math-Verify 0.8.0.
- [Subject capture](subjects/capture.py) and [calibration](subjects/calibration.py) show how the question-only condition was measured. [Analysis](../results/subjects/stats.py) operates on the saved matrices.

These are scientific source snapshots and excerpts. Local paths and imports reflect the original training setup. Machine orchestration, private inputs, device setup and unrelated experiments have been left out. Use the root verifier and figure scripts for runnable offline entry points.
