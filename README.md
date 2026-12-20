# How Early Can We Predict Which Neurons a Token Needs?

**Planning Per-Neuron Masks in SwiGLU Language Models**

Travis Waters · December 2026 preprint · v1.2.0

[Read the paper](paper/Waters_2026_Early_Neuron_Prediction.pdf) · [Find a table or figure](PAPER-INDEX.md) · [LaTeX source](paper/source/main.tex) · [Source ZIP](paper/Waters_2026_arXiv_source.zip) · [Submission fields](paper/arXiv%20submission%20fields.txt) · [Planner weights](checkpoints/README.md)

Qwen has 28 layers. Suppose we stop after the second. Can we already tell which neurons to keep in layer 28? The Neural Transformer (NT) uses an early hidden state and a record of the previous token’s strong activations to plan per-neuron masks for later layers. We train NT while keeping each language model frozen.

![Figure 4. Qwen perplexity and GSM8K accuracy versus readout depth, with and without previous-token history. The third panel holds the target layers fixed.](paper/depth.png)

### What changes when we wait?

When we move the decision later, the planner usually has fewer layers left to predict. In the right panel above, every planner predicts exactly the same twelve masks, for Qwen layers 17–28. Reading layer 16 instead of layer 2 improves GSM8K accuracy by **7.96 percentage points** without explicit history (50.91% versus 49.94% of target neurons kept). With history, the gain falls to **3.11 points** (49.85% versus 50.12% kept). These are single-seed comparisons. [See the paired intervals and design](results/fixed-targets/README.md).

The paper also asks whether worked solutions can help an early planner, how well those gains transfer, and whether the neurons NT selects vary by subject. The results suggest that previous-token history, later hidden states and task-specific training can partly compensate for one another on GSM8K.

| Question | Evidence |
|---|---|
| What happens to text and downstream accuracy when we keep fewer neurons? | [Calibration, baselines and original depth sweep](results/base/README.md) |
| Does the advantage of a later state persist with the same target layers? | [Fixed-target comparison](results/fixed-targets/) |
| Does math adaptation help across seeds and benchmarks? | [GSM8K](results/transfer/GSM8K.md) · [SVAMP and MATH-500](results/transfer/TRANSFER.md) |
| Are selections more similar within MMLU subjects? | [Subject matrices and method](results/subjects/) · [Interactive chart](paper/MMLU-neuron-similarity.html) |
| Does the math advantage change with depth? | [Three-seed depth comparison](results/depth-adaptation/) |

### Does this result come for free?

[Does an untrained projection reproduce the MMLU subject gap?](results/subjects/random_projection/) A random selector also gave more similar masks to questions from the same subject in all 57 subjects. With question-only prompts, the within-minus-across gap was **0.08257 for trained NT** (50.31% kept) and **0.04431 for random projections** (50.00% kept). The paired difference was +0.03827 [0.02865, 0.04807]. Section 7.3 and Appendix B explain what the comparison tells us and why the difference cannot be attributed entirely to training.

### Verify from saved observations

Run these commands with Python 3.10 or later. NumPy is the only required package for the offline checks.

~~~sh
git clone --branch v1.2.0 https://github.com/travishub09/Early-Neuron-Prediction.git
cd Early-Neuron-Prediction
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python verify.py
~~~

The checker verifies file digests, reproduces the baseline ledger, pairs question scores, recalculates retention and bootstrap intervals, and repeats the MMLU permutation test from the saved matrices. It runs locally without a GPU or model download. It starts from scored observations, so it cannot verify generation or grading from scratch.

### Rebuild the figures and paper

~~~sh
python -m pip install -r plots/requirements.txt
python plots/figures.py
~~~

The nine regenerated PDFs go to `rebuilt-figures/`. The [paper source](paper/source/) includes the figure files used for this version. With Tectonic installed, run `cd paper/source && tectonic main.tex`. To explore the 57 MMLU subjects, download the [HTML file](paper/MMLU-neuron-similarity.html) and open it in a browser. It works offline.

### Scope and reuse

- The [method snapshots](methods/README.md) document the training and scoring routines. The [weight inventory](checkpoints/README.md) identifies which checkpoints are downloadable. Full retraining also requires the original data, frozen models, tokenizer revisions and runtime setup.
- Thresholds target average retention. Actual retention differs across tasks and is recorded with each comparison. Intervals over questions condition on fitted planners. Adaptation seeds share starting weights.
- The quality experiments apply masks in dense operations. Retention measures neuron selection. The separate CPU weight-streaming measurements are described in Appendix A.
- The [paper index](PAPER-INDEX.md) follows this version’s numbering. The source ledger under `results/base` preserves historical identifiers for reproducibility.

Please cite the [preprint](paper/Waters_2026_Early_Neuron_Prediction.pdf) using [CITATION.cff](CITATION.cff). The manuscript discloses AI assistance with code, analysis, writing and figures.
