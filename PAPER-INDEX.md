# Guide to the preprint

[PDF](paper/Waters_2026_Early_Neuron_Prediction.pdf) · [LaTeX](paper/source/main.tex) · [Offline verifier](verify.py)

The numbers below follow the December 2026 revised preprint. Tables give retention in parentheses unless stated otherwise. Differences in accuracy are in percentage points. Ledger row references below are **zero-based JSON array indices** in the [historical measurement ledger](results/base/paper/measurements.json). Its source paths start in [results/base](results/base/). Those old section names predate this manuscript.

| Table | Page | Measurement and source |
|---|---:|---|
| 1 | 3 | Training stages and planner sizes. Ledger 0–14 and [training configurations](results/base/baseline/configs/). |
| 2 | 3 | GSM8K text-fit and task-fit accuracy, paired intervals and recovery. Filter the ledger by arm containing `gsm8k` and [inspect the model observations](results/base/baseline/reasoning/). |
| 3 | 4 | Local magnitude comparison. Ledger 528–569 and [paired scores](results/base/magnitude/). |
| 4 | 4 | Qwen text quality. Ledger 309–310, 325–326, 383–384, 486–487 and 524–527. |
| 5 | 4 | MMLU accuracy. Filter the ledger by arm containing `mmlu`. The task-fit Qwen condition was not run. |
| 6 | 4 | HellaSwag length-normalized accuracy. Ledger 226–243 and [Mistral comparisons](results/base/baseline/results/mistral--mistral-comparisons-v1/raw/). |
| 7 | 5 | Perplexity versus realized retention. Ledger 38–165 includes document bootstrap bounds. |
| 8 | 5 | Original [Qwen depth sweep](results/base/commit-depth/comparison.json). Retention covers layers 3–28. |
| 9 | 6 | [Fixed-target arms and paired contrasts](results/fixed-targets/analysis.json). Use `suffix_pct` for retention over layers 17–28. |
| 10 | 7 | [GSM8K adaptation means](results/transfer/GSM8K.md) and [held-out text](results/transfer/estimates/). Text retention and generated-answer retention are separate. |
| 11 | 8 | [MMLU subject correlations](results/subjects/). The [random projection comparison](results/subjects/random_projection/) uses question-only prompts and ten draws. Mask and hidden-block results use separate representation matrices. |
| 12 | 9 | [Adaptation by depth](results/depth-adaptation/analysis.json). Use the three individual arms per condition and the paired contrasts at each depth. |
| 13 | 10 | [Seed pairs](results/transfer/GSM8K.md), [transfer](results/transfer/TRANSFER.md) and [calibration diagnostics](results/transfer/estimates/calibration.json). Withheld or absent runs contribute no scores. |
| 14 | 12 | Mistral continuation perplexity. Ledger 174–209. Compare within a row. The long prompts use WikiText-2 and the short prompts use the mixed text set. |

The CPU-streaming comparison in Appendix A uses ledger entries 600–612 and [the source timing records](results/base/baseline/results/mistral--gather-latency-v3/raw/). It is a separate timing protocol.

| Figure | Input | Output |
|---|---|---|
| 1 | NT architecture, Section 3 | [Planner](paper/source/figures/planner.pdf) |
| 2 | Tables 2 and 5 | [Calibration](paper/source/figures/calibration.pdf) |
| 3 | Table 7 | [Retention](paper/source/figures/retention.pdf) |
| 4 | Tables 8 and 9 | [Depth](paper/source/figures/depth.pdf) |
| 5 | Fixed-target design, Section 6.2 | [Layer diagram](paper/source/figures/fixed-logic.pdf) |
| 6 | Table 13 | [Transfer](paper/source/figures/transfer.pdf) |
| 7 | Table 11, the [trained matrices](results/subjects/) and [random projection grids](results/subjects/random_projection/grids/) | [Subject gaps](paper/source/figures/subjects.pdf) |
| 8 | Table 12 | [Adaptation by depth](paper/source/figures/specialization.pdf) |
| 9 | [Question-only MMLU](results/subjects/question-only/summary.json) | [Subject matrix](paper/source/figures/subject-matrix.pdf) |

[Figure scripts](plots/figures.py) use the relative paths in this repository. The full set of checked artifacts is listed in [SHA256SUMS](SHA256SUMS).
