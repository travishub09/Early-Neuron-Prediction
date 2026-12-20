# Does a random projection reproduce the MMLU subject gap?

**Section 7.3, Table 11, Figure 7 and Appendix B.** This control was run after the analysis in preprint v1.1.2 and incorporated in v1.2.0. It reuses the question-only MMLU test set. The reference is a single trained Mistral NT-50 checkpoint.

A subject gap appears even without training a neuron selector. Across ten draws of the random selector, the mean gap was **0.04431** at 50.00% retention. NT’s gap was **0.08257** at 50.31% retention. The paired difference was **+0.03827** in Pearson correlation units (95% subject bootstrap interval **[0.02865, 0.04807]**). All calculations use unrounded values.

| Selector | Kept | Same subject | Different subjects | Difference | 95% subject interval | Positive subjects |
|---|---:|---:|---:|---:|---:|---:|
| Trained NT-50 | 50.31% | 0.73365 | 0.65108 | 0.08257 | [0.07099, 0.09438] | 57/57 |
| Random projection, mean | 50.00% | 0.85330 | 0.80899 | 0.04431 | [0.03911, 0.05092] | 57/57 |

The random masks had **higher correlations overall**. Their correlations were high even for unrelated subjects, so the difference between same-subject and different-subject questions was smaller. The trained gap exceeded the random mean in 46 of 57 subjects. The subject counts describe direction, without separate significance tests for each subject.

![Within-minus-across correlations for NT and random projection, overall and by Mistral layer](comparison.png)

[Vector figure](comparison.pdf) · [Full-precision estimates](comparison.json) · [Protocol](protocol.json) · [Verification summary](audit.json)

## What was held fixed?

We replayed all 14,042 prompts using the original Mistral-7B-v0.1 checkpoint and question-only calibration. The trained masks matched the earlier run bit for bit. The [original inclusion flags and halves](../question-only/observations.json.gz) give the same 13,711 distinct questions and 57 subjects. We measure selection at the final colon of the answer cue, with no subject heading or demonstrations.

For every draw and each of the 30 routed layers, we sampled a separate 4,096 × 14,336 matrix of independent standard normal values. Every question in that layer and draw used the **same matrix**. We projected the current token’s layer-2 residual directly and kept the 7,168 largest signed scores. Ties at the cutoff go to smaller indices. No weights were trained on the questions. The control uses a pretrained Mistral state, so the input itself can carry subject information.

## What does the comparison test?

Each gap is the equally weighted mean across subjects of the within-subject Pearson correlation minus the mean correlation with other subjects. We first average over routed layers. For each subject we subtract the mean across random draws from its trained gap. We resample those paired differences 5,000 times. The percentile interval conditions on the split, the shared comparison pool, the trained checkpoint and the ten random draws. The sample SD across random gaps was 0.00014 and the range was 0.04408–0.04449.

Both the trained matrix and mean random matrix give one-sided p = 0.0001 under 9,999 label permutations. These test association within each method. The paired interval above addresses the difference between methods.

**Interpretation.** The learned system exhibits stronger subject separation than this specific random baseline. NT also receives previous-token history, predicts masks sequentially and uses calibrated thresholds. The control uses an exact half per layer. Those differences prevent attributing the entire excess to training. The random masks were never applied to Mistral. This comparison cannot establish which neurons the model needs to answer a question correctly.

## Reproduce the statistics

From the repository root, with NumPy installed, run

~~~sh
python -m results.subjects.random_projection.check
~~~

For the figure, install the plotting dependencies in [plots/requirements.txt](../../../plots/requirements.txt) and run

~~~sh
python -m results.subjects.random_projection.plot
~~~

The figure is written to `rebuilt-figures/random-projection/`. The root verifier also checks the comparison.

- [Grids](grids/) contains the ten random cross-half matrices and the trained reference. The axes are routed layer, subject in half A and subject in half B. The trained matrix here was reconstructed in double precision from the same packed binary masks. It agrees with the [original GPU calculation](../question-only/summary.json) at the reported precision.
- [Analysis](analysis.py) uses the same [subject statistics](../stats.py) as Table 11. [Projection code](project.py) implements the transformation for separately supplied hidden states. It uses the [eligible row order](eligible-order.npy) and the generator settings in the protocol. [Mask digests](random-record.json) cover the packed random outputs by draw and layer.
- [The offline checks](check.py) start from the published matrices. They recompute the estimates, permutations, uncertainty intervals, draw summaries and paired contrast. They do not regenerate hidden states or independently replay the trained checkpoint. Prompt text, answer keys and hidden-state tensors are excluded.

Codex assisted with the experiment, verification and documentation.
