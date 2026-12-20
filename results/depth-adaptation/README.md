# Worked solutions at different commit depths

Section 7.4 compares math and general-text adaptation on Qwen at depths 2, 4, 8 and 16. Within a depth, the two planners share a starting checkpoint, use explicit history and predict the same layers. Across depths the number of predicted layers changes. Layer 2 reuses the [three adaptation pairs](../transfer/GSM8K.md).

[Estimates](analysis.json) · [Question records](questions.json.gz) · [Calibration and configuration](settings.json) · [Training traces](training.json) · [Weight digests](checkpoints.json)

In `analysis.json`, each arm provides accuracy and retention in percent. For Figure 8 and Table 12, average the three arm values for each depth and training condition. Within each seed subtract general accuracy from math accuracy before rounding. The interaction is the change in this gap relative to layer 2. The verifier resamples 1,319 questions with replacement 10,000 times using shared draws across paired conditions and seeds. The sample SD across the three seeds describes adaptation variability.

The training settings, checkpoint hashes and first, every hundredth and final logged observation here cover the newly adapted arms. [Layer-2 training records](../transfer/training.json) include both models. Calibration target and retention exceptions are documented below Table 12.
