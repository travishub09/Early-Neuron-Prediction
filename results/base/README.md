# Base experiments

These measurements support the calibration, text quality, magnitude reference, original depth sweep, first adaptation seed and CPU-streaming comparison. The [paper index](../../PAPER-INDEX.md) maps the current manuscript to the archived source ledger.

| Files | What they contain |
|---|---|
| [baseline](baseline/) | Model settings, per-document losses, per-question accuracy and retention, baseline implementation comparisons, timing data and the original numerical extraction routines |
| [commit-depth](commit-depth/) | [Variable-target sweep](commit-depth/comparison.json), scored questions, layer budgets and document measurements |
| [magnitude](magnitude/) | Paired local, calibrated and dense observations for each model |
| [math-adaptation](math-adaptation/) | The first seed’s controls, thresholds, text scores and arithmetic comparisons. See [transfer](../transfer/) for all three seeds. |
| [paper/measurements.json](paper/measurements.json) | Historical numerical index. Paths are relative to this directory. |

Run `python verify.py` in this directory for just the base tests. The [root verifier](../../verify.py) includes them. The baseline ledger and the later measurement index have distinct historical numbering. Some old rows record additional controls. The guide uses only rows supporting the current preprint.

This export was derived from the published results at revision `5191af6`. Row-level benchmark records preserve the scoring indicators and sufficient statistics used by the verifier. The export omits generated solutions, answer keys and training text. Checksums under baseline cover the exported representation. Historical data quality and provenance vary across collections. This archive does not establish prospective registration of the older runs.
