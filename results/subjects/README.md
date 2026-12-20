# Which MMLU subjects receive similar masks?

[Question-only estimates](question-only/summary.json) · [Five-shot estimates](five-shot/summary.json) · [Protocol](protocol.json) · [Statistics](stats.py) · [Interactive chart](../../paper/MMLU-neuron-similarity.html)

**Section 7.3 control.** [Random projection of the same layer-2 state](random_projection/) tests how much subject separation an untrained selector can produce. The question-only comparison appears in Table 11 and Figure 7. Figure 9 shows the trained question-only matrix.

The question-only condition removes both the subject heading and the demonstrations. We fitted a threshold shift on 758 validation prompts and checked it on 728 separate prompts. The standard five-shot condition uses its own calibration. The same frozen Mistral planner scores the final prompt token in both conditions. This is a single-seed analysis.

Each of the two prompt folders includes the following files.

- `observations.json.gz` contains one row per test question with its index, subject, inclusion flag, split half for included questions, correctness and retained neuron count per layer. The analysis excludes every occurrence of duplicated stems or document hashes, leaving 13,711 of 14,042 questions.
- `mask.npy`, `block1.npy` and `block2.npy` are arrays of shape 30 × 57 × 57. Axes are layer or planner step, subject in half A and subject in half B. Use the subject ordering in `summary.json`. The mask represents Mistral neurons kept by NT. The other two signals are post-GELU vectors inside NT.
- `calibration.json` contains the threshold trial summaries, the chosen offsets and the independent confirmation. Retention in Table 11 is measured on eligible test questions. It is 50.31% for question-only and 51.10% for five-shot.
- `summary.json` contains the means, symmetric matrices, layer gaps, individual subject gaps, intervals and permutation results. The asymmetric input grids preserve the two halves for the permutation test.

For each question and layer, center the vector and normalize it to unit length. Assign a zero contribution to a constant vector. Average the vectors within each half and subject, then take dot products across halves. This gives the mean pairwise Pearson correlation for distinct questions. The [verifier](../../verify.py) starts from these dot products, weights subjects equally and repeats the 9,999 permutations and 5,000 bootstrap draws.

The matrices support verification of the reported statistics. They do not reconstruct individual activation vectors. Vocabulary and question style may contribute to the observed association. An association between subject and selected sets does not establish specialization of individual neurons.
