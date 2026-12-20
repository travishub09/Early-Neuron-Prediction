# Held-out transfer audit

The prespecified joint transfer criterion required complete pairs, every paired gap positive, the lower endpoint of each mean accuracy interval above zero, and all absolute retention gaps at most one percentage point. None of the four model and task combinations met all conditions. The two Qwen SVAMP and one SmolLM3 MATH-500 math arms outside the confirmation band have no test scores. The final unpaired SmolLM3 control was never run.

Accuracy and execution-weighted retention are percentages. Differences are percentage points. Intervals use 10,000 shared paired question resamples at 95% confidence conditional on the observed seeds. Sample SD describes adaptation variation from shared parents. A retention gap over one point prevents attribution of the full gap to selection. These masked tests measure quality only.

The first Qwen MATH-500 pair slightly exceeds the retention tolerance before rounding. Parse failures and length stops may overlap. [Calibration diagnostics](estimates/calibration.json) · [Protocol and verification](README.md)

## Qwen3-1.7B on SVAMP

SVAMP four-shot strict decimal. [Full estimates and intervals](estimates/qwen-svamp-audit.json)

- math-20261216 — Confirmation outside 45–55%, test withheld.
- math-20261217 — Confirmation outside 45–55%, test withheld.

| Arm | Correct | Accuracy | Kept | Parse failures | Length caps |
|---|---:|---:|---:|---:|---:|
| dense | 602 | 60.20 | 100.00 | 2 | 0 |
| general-20261203 | 531 | 53.10 | 50.41 | 0 | 0 |
| general-20261216 | 517 | 51.70 | 49.38 | 1 | 0 |
| general-20261217 | 541 | 54.10 | 49.74 | 0 | 0 |
| math-20261203 | 524 | 52.40 | 51.55 | 0 | 0 |
| teal | 605 | 60.50 | 48.84 | 1 | 0 |

| Comparison | Difference [95% CI] | Kept A / B | Kept gap | Match | Wins / losses |
|---|---:|---:|---:|---|---:|
| general-20261203 minus dense | -7.10 [-9.60, -4.60] | 50.41 / 100.00 | -49.59 | dense reference | 47 / 118 |
| general-20261203 minus teal | -7.40 [-9.90, -4.90] | 50.41 / 48.84 | 1.57 | imperfect | 48 / 122 |
| general-20261216 minus dense | -8.50 [-11.00, -6.00] | 49.38 / 100.00 | -50.62 | dense reference | 39 / 124 |
| general-20261216 minus teal | -8.80 [-11.40, -6.30] | 49.38 / 48.84 | 0.53 | yes | 43 / 131 |
| general-20261217 minus dense | -6.10 [-8.60, -3.60] | 49.74 / 100.00 | -50.26 | dense reference | 50 / 111 |
| general-20261217 minus teal | -6.40 [-8.90, -3.90] | 49.74 / 48.84 | 0.90 | yes | 50 / 114 |
| math-20261203 minus dense | -7.80 [-10.20, -5.40] | 51.55 / 100.00 | -48.45 | dense reference | 40 / 118 |
| math-20261203 minus general-20261203 | -0.70 [-2.80, 1.40] | 51.55 / 50.41 | 1.14 | imperfect | 57 / 64 |
| math-20261203 minus teal | -8.10 [-10.50, -5.70] | 51.55 / 48.84 | 2.71 | imperfect | 40 / 121 |
| teal minus dense | 0.30 [-0.70, 1.40] | 48.84 / 100.00 | -51.16 | dense reference | 16 / 13 |

Three-seed contrast unavailable.

## SmolLM3-3B on SVAMP

SVAMP four-shot strict decimal. [Full estimates and intervals](estimates/smollm3-svamp-audit.json)


| Arm | Correct | Accuracy | Kept | Parse failures | Length caps |
|---|---:|---:|---:|---:|---:|
| dense | 549 | 54.90 | 100.00 | 19 | 4 |
| general-20261203 | 403 | 40.30 | 47.15 | 13 | 0 |
| general-20261216 | 411 | 41.10 | 44.50 | 15 | 2 |
| general-20261217 | 410 | 41.00 | 45.89 | 15 | 1 |
| math-20261203 | 423 | 42.30 | 42.58 | 10 | 5 |
| math-20261216 | 430 | 43.00 | 38.35 | 16 | 12 |
| math-20261217 | 418 | 41.80 | 40.45 | 13 | 9 |
| teal | 558 | 55.80 | 45.79 | 20 | 7 |

| Comparison | Difference [95% CI] | Kept A / B | Kept gap | Match | Wins / losses |
|---|---:|---:|---:|---|---:|
| general-20261203 minus dense | -14.60 [-17.40, -11.80] | 47.15 / 100.00 | -52.85 | dense reference | 39 / 185 |
| general-20261203 minus teal | -15.50 [-18.30, -12.80] | 47.15 / 45.79 | 1.36 | imperfect | 35 / 190 |
| general-20261216 minus dense | -13.80 [-16.60, -11.10] | 44.50 / 100.00 | -55.50 | dense reference | 37 / 175 |
| general-20261216 minus teal | -14.70 [-17.50, -12.00] | 44.50 / 45.79 | -1.29 | imperfect | 37 / 184 |
| general-20261217 minus dense | -13.90 [-16.70, -11.10] | 45.89 / 100.00 | -54.11 | dense reference | 39 / 178 |
| general-20261217 minus teal | -14.80 [-17.60, -12.00] | 45.89 / 45.79 | 0.10 | yes | 37 / 185 |
| math-20261203 minus dense | -12.60 [-15.30, -10.00] | 42.58 / 100.00 | -57.42 | dense reference | 37 / 163 |
| math-20261203 minus general-20261203 | 2.00 [-0.20, 4.20] | 42.58 / 47.15 | -4.58 | imperfect | 74 / 54 |
| math-20261203 minus teal | -13.50 [-16.20, -10.90] | 42.58 / 45.79 | -3.22 | imperfect | 33 / 168 |
| math-20261216 minus dense | -11.90 [-14.60, -9.30] | 38.35 / 100.00 | -61.65 | dense reference | 40 / 159 |
| math-20261216 minus general-20261216 | 1.90 [-0.30, 4.00] | 38.35 / 44.50 | -6.15 | imperfect | 71 / 52 |
| math-20261216 minus teal | -12.80 [-15.50, -10.20] | 38.35 / 45.79 | -7.44 | imperfect | 37 / 165 |
| math-20261217 minus dense | -13.10 [-15.80, -10.40] | 40.45 / 100.00 | -59.55 | dense reference | 39 / 170 |
| math-20261217 minus general-20261217 | 0.80 [-1.30, 2.90] | 40.45 / 45.89 | -5.44 | imperfect | 65 / 57 |
| math-20261217 minus teal | -14.00 [-16.70, -11.40] | 40.45 / 45.79 | -5.34 | imperfect | 34 / 174 |
| teal minus dense | 0.90 [-0.20, 2.00] | 45.79 / 100.00 | -54.21 | dense reference | 21 / 12 |

| Across seeds | Mean ± sample SD |
|---|---:|
| math pct | 42.37 ± 0.60 |
| general pct | 40.80 ± 0.44 |
| math retention pct | 40.46 ± 2.11 |
| general retention pct | 45.85 ± 1.33 |
| math minus general pp | 1.57 ± 0.67 |

Paired interval for the mean difference [-0.10, 3.23]. Cell criterion unmet.

## Qwen3-1.7B on MATH-500

MATH-500 four-shot final box and strict symbolic grading. [Full estimates and intervals](estimates/qwen-math500-audit.json)


| Arm | Correct | Accuracy | Kept | Parse failures | Length caps |
|---|---:|---:|---:|---:|---:|
| dense | 203 | 40.60 | 100.00 | 94 | 60 |
| general-20261203 | 102 | 20.40 | 47.42 | 158 | 102 |
| general-20261216 | 125 | 25.00 | 50.29 | 111 | 74 |
| general-20261217 | 112 | 22.40 | 48.95 | 140 | 87 |
| math-20261203 | 131 | 26.20 | 48.42 | 134 | 87 |
| math-20261216 | 117 | 23.40 | 46.18 | 144 | 108 |
| math-20261217 | 130 | 26.00 | 48.21 | 133 | 85 |
| teal | 206 | 41.20 | 49.37 | 89 | 48 |

| Comparison | Difference [95% CI] | Kept A / B | Kept gap | Match | Wins / losses |
|---|---:|---:|---:|---|---:|
| general-20261203 minus dense | -20.20 [-24.80, -15.80] | 47.42 / 100.00 | -52.58 | dense reference | 25 / 126 |
| general-20261203 minus teal | -20.80 [-25.40, -16.20] | 47.42 / 49.37 | -1.95 | imperfect | 26 / 130 |
| general-20261216 minus dense | -15.60 [-20.00, -11.40] | 50.29 / 100.00 | -49.71 | dense reference | 28 / 106 |
| general-20261216 minus teal | -16.20 [-20.40, -12.00] | 50.29 / 49.37 | 0.93 | yes | 25 / 106 |
| general-20261217 minus dense | -18.20 [-22.60, -13.60] | 48.95 / 100.00 | -51.05 | dense reference | 25 / 116 |
| general-20261217 minus teal | -18.80 [-23.00, -14.60] | 48.95 / 49.37 | -0.41 | yes | 21 / 115 |
| math-20261203 minus dense | -14.40 [-18.80, -10.00] | 48.42 / 100.00 | -51.58 | dense reference | 29 / 101 |
| math-20261203 minus general-20261203 | 5.80 [1.80, 9.80] | 48.42 / 47.42 | 1.00 | imperfect | 66 / 37 |
| math-20261203 minus teal | -15.00 [-19.40, -10.80] | 48.42 / 49.37 | -0.95 | yes | 29 / 104 |
| math-20261216 minus dense | -17.20 [-21.60, -12.80] | 46.18 / 100.00 | -53.82 | dense reference | 25 / 111 |
| math-20261216 minus general-20261216 | -1.60 [-5.40, 2.00] | 46.18 / 50.29 | -4.12 | imperfect | 40 / 48 |
| math-20261216 minus teal | -17.80 [-22.00, -13.60] | 46.18 / 49.37 | -3.19 | imperfect | 21 / 110 |
| math-20261217 minus dense | -14.60 [-18.80, -10.60] | 48.21 / 100.00 | -51.79 | dense reference | 22 / 95 |
| math-20261217 minus general-20261217 | 3.60 [0.00, 7.20] | 48.21 / 48.95 | -0.75 | yes | 54 / 36 |
| math-20261217 minus teal | -15.20 [-19.40, -11.00] | 48.21 / 49.37 | -1.16 | imperfect | 25 / 101 |
| teal minus dense | 0.60 [-2.40, 3.60] | 49.37 / 100.00 | -50.63 | dense reference | 33 / 30 |

| Across seeds | Mean ± sample SD |
|---|---:|
| math pct | 25.20 ± 1.56 |
| general pct | 22.60 ± 2.31 |
| math retention pct | 47.60 ± 1.24 |
| general retention pct | 48.89 ± 1.44 |
| math minus general pp | 2.60 ± 3.80 |

Paired interval for the mean difference [0.13, 5.07]. Cell criterion unmet.

## SmolLM3-3B on MATH-500

MATH-500 four-shot final box and strict symbolic grading. [Full estimates and intervals](estimates/smollm3-math500-audit.json)

- math-20261217 — Confirmation outside 45–55%, test withheld.
- general-20261217 — Not run. The dispatcher stopped after the paired math arm failed confirmation. The unpaired control was never started.

| Arm | Correct | Accuracy | Kept | Parse failures | Length caps |
|---|---:|---:|---:|---:|---:|
| dense | 191 | 38.20 | 100.00 | 119 | 86 |
| general-20261203 | 62 | 12.40 | 44.83 | 218 | 191 |
| general-20261216 | 58 | 11.60 | 45.60 | 210 | 176 |
| math-20261203 | 76 | 15.20 | 45.23 | 214 | 164 |
| math-20261216 | 96 | 19.20 | 47.24 | 177 | 150 |
| teal | 179 | 35.80 | 47.44 | 120 | 85 |

| Comparison | Difference [95% CI] | Kept A / B | Kept gap | Match | Wins / losses |
|---|---:|---:|---:|---|---:|
| general-20261203 minus dense | -25.80 [-30.40, -21.40] | 44.83 / 100.00 | -55.17 | dense reference | 18 / 147 |
| general-20261203 minus teal | -23.40 [-27.80, -19.00] | 44.83 / 47.44 | -2.61 | imperfect | 16 / 133 |
| general-20261216 minus dense | -26.60 [-31.20, -22.20] | 45.60 / 100.00 | -54.40 | dense reference | 17 / 150 |
| general-20261216 minus teal | -24.20 [-28.40, -20.00] | 45.60 / 47.44 | -1.83 | imperfect | 13 / 134 |
| math-20261203 minus dense | -23.00 [-27.20, -18.60] | 45.23 / 100.00 | -54.77 | dense reference | 15 / 130 |
| math-20261203 minus general-20261203 | 2.80 [-0.80, 6.40] | 45.23 / 44.83 | 0.40 | yes | 47 / 33 |
| math-20261203 minus teal | -20.60 [-24.80, -16.40] | 45.23 / 47.44 | -2.20 | imperfect | 17 / 120 |
| math-20261216 minus dense | -19.00 [-23.20, -14.60] | 47.24 / 100.00 | -52.76 | dense reference | 23 / 118 |
| math-20261216 minus general-20261216 | 7.60 [4.20, 11.00] | 47.24 / 45.60 | 1.64 | imperfect | 58 / 20 |
| math-20261216 minus teal | -16.60 [-20.80, -12.40] | 47.24 / 47.44 | -0.20 | yes | 23 / 106 |
| teal minus dense | -2.40 [-6.00, 1.20] | 47.44 / 100.00 | -52.56 | dense reference | 37 / 49 |

Three-seed contrast unavailable.
