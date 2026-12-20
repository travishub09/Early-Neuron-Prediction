# Layer-2 adaptation and transfer

Travis Waters · December 17, 2026 · Adaptation and transfer results

## Results

[Per-seed GSM8K comparisons](GSM8K.md) · [SVAMP and MATH-500 results](TRANSFER.md) · [Calibration diagnostics](estimates/calibration.json)

Math continuation improved GSM8K accuracy in every pair and raised held-out text perplexity in every pair. Each model shares one parent planner. The two new SmolLM3 pairs kept fewer neurons than their controls and exceeded the matching tolerance. The local magnitude reference still achieved the highest accuracy among the masked methods.

The evidence for transfer is mixed. Qwen has a positive mean MATH-500 gap with a reversal on one seed. SmolLM3 has a small mean SVAMP gain whose interval spans zero. The remaining two model and task combinations have incomplete pairs. These data do not establish consistent transfer.

## Protocol

Each planner chooses the remaining MLP masks after layer two of its frozen backbone. The math and general-text continuations match input lengths, loss positions and update counts. The original seed is 20261203. Seeds 20261216 and 20261217 change adaptation randomness and control spans. The GSM8K protocol uses eight demonstrations. The four-shot transfer evaluations use SVAMP and MATH-500 only for testing. Demonstrations, threshold fitting and confirmation come from separate MAWPS or MATH training examples.

Each sparse transfer condition fits on 64 prompts and confirms on 64 others. Only confirmation within 45–55% permits testing. The budget match uses unrounded execution-weighted retention measured on the test. Each answer receives equal weight for accuracy. A missing test has no score. General text uses a separate validation calibration. Dense and local magnitude arms are shared across adaptation seeds within each model and benchmark.

## Reproduce the comparisons

From this folder run `python3 check.py` with Python 3.10 or later and NumPy installed. The verified configuration used Python 3.13 and NumPy 2.3.1. No network, GPUs, model weights or answer keys are needed. Run `python3 figures.py` with Matplotlib to regenerate the four PDF figures under `rebuilt-figures/`.

The checker replays the 10,000 paired draws for each model and task, checks the accuracy and execution-weighted retention estimates, confidence bounds, discordant counts and seed summaries, and recomputes stratified text comparisons from document-level observations. It checks scoring failure and length counts on the two transfer tests. It starts from saved correctness indicators. It does not regenerate solutions, regrade raw answers or repeat training. The grader source is included for inspection. Its optional symbolic dependency is Math-Verify 0.8.0.

## Files

[Training traces](training.json) include sampled steps and selected configuration fields for the twelve adaptation runs. Traces retain the first, every hundredth and final logged observation.

- `data/` holds compact gzip-compressed JSON observations keyed by condition, plus the question manifest and method settings. Question IDs, hashes and recorded scores support pairing. Benchmark text, generated solutions, answer keys and model weights are omitted.
- `estimates/` holds paired summaries, depth records and calibration histories. The transfer summaries distinguish `withheld`, `not_run` and scored arms. An absent seed pair has no imputed result.
- [Base measurements and verifier](../base/) cover the earlier depth and timing experiments. See the [current paper index](../../PAPER-INDEX.md) for table numbers.

## Scope

The question intervals condition on the fitted planners. A seed changes the continuation training and sampling of general-text spans, while each model uses one shared parent. Ranking accuracy, generated accuracy and text loss use distinct protocols. The main masked measurements do not establish an inference speedup.

Codex assisted with experiment execution, verification, analysis and drafting.
