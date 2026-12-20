# GSM8K across adaptation seeds

The math continuation scored higher than the equal-token general continuation in every pair. All Qwen pairs met the retention tolerance. The new SmolLM3 math runs kept fewer units than their controls and missed that tolerance. The local magnitude reference scored higher than every adapted planner in raw accuracy. The paired estimates below include both reference scores.

GSM8K eight-shot strict. Accuracy and execution-weighted retention appear as percentages. Differences are math minus general in percentage points. Brackets show paired 95% intervals from 10,000 shared question resamples conditional on the observed seeds. Mean rows show sample SD across adaptation seeds. An asterisk marks an absolute retention gap over one percentage point. Each family shares one parent. These results measure accuracy under masking and cannot establish inference speed.

| Model | Adaptation seed | Math accuracy | General accuracy | Math kept | General kept | Accuracy gap [CI] | Kept gap |
|---|---|---:|---:|---:|---:|---:|---:|
| qwen | 20261203 | 68.16% | 53.53% | 48.90% | 48.21% | +14.63 [11.90, 17.29] | +0.69 |
| qwen | 20261216 | 65.96% | 53.07% | 48.34% | 48.10% | +12.89 [10.16, 15.62] | +0.24 |
| qwen | 20261217 | 66.49% | 54.66% | 50.00% | 49.26% | +11.83 [9.17, 14.48] | +0.75 |
| qwen | Mean ± SD | 66.87% ± 1.15 | 53.75% ± 0.82 | 49.08% ± 0.85 | 48.52% ± 0.64 | +13.12 ± 1.42 [11.14, 15.11] | — |
| smollm3 | 20261203 | 54.36% | 29.49% | 46.33% | 45.54% | +24.87 [22.06, 27.82] | +0.79 |
| smollm3 | 20261216 | 53.60% | 34.27% | 45.69% | 47.04% | +19.33 [16.38, 22.21] | -1.35 * |
| smollm3 | 20261217 | 53.68% | 33.89% | 47.01% | 48.27% | +19.79 [16.98, 22.67] | -1.26 * |
| smollm3 | Mean ± SD | 53.88% ± 0.42 | 32.55% ± 2.65 | 46.35% ± 0.66 | 46.95% ± 1.36 | +21.33 ± 3.07 [19.26, 23.45] | — |

## Supporting results

- [qwen paired estimates, wins, losses, dense and local magnitude comparisons](estimates/qwen-gsm8k-paired.json)
- [qwen held-out text quality and paired document estimates](estimates/qwen-text-paired.json)
- [smollm3 paired estimates, wins, losses, dense and local magnitude comparisons](estimates/smollm3-gsm8k-paired.json)
- [smollm3 held-out text quality and paired document estimates](estimates/smollm3-text-paired.json)
