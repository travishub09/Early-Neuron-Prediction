"""Offline numerical checks. Run with python -m results.subjects.random_projection.check."""
from pathlib import Path
import gzip
import json

import numpy as np

from .analysis import comparison

HERE = Path(__file__).resolve().parent


def load(name):
    return json.loads((HERE / name).read_text())


def compare(expected, actual):
    if isinstance(expected, dict):
        for key, value in expected.items():
            compare(value, actual[key])
    elif isinstance(expected, list) and expected and isinstance(expected[0], dict):
        for value, item in zip(expected, actual, strict=True):
            compare(value, item)
    elif isinstance(expected, (str, bool)) or (
        isinstance(expected, list) and expected and isinstance(expected[0], str)
    ):
        assert expected == actual
    else:
        np.testing.assert_allclose(expected, actual, atol=1e-11, rtol=1e-11)


def verify():
    if not __debug__:
        raise RuntimeError('Run without -O to enable all checks.')
    spec = load('protocol.json')['random_control']
    names = spec['subjects']
    counts = np.array(spec['counts'])
    saved = load('comparison.json')
    other = load('../question-only/summary.json')
    assert names == other['subjects'] == saved['subjects']
    assert spec['replicates'] == saved['draw_count'] == 10
    assert spec['shape'] == [4096, 14336] and spec['k'] == 7168
    assert saved['random_retention'] == spec['k'] / spec['shape'][1] == .5
    with gzip.open(HERE.parent / 'question-only/observations.json.gz', 'rt') as f:
        rows = json.load(f)
    assert len(rows) == saved['questions'] == 14042
    eligible = [q for q in rows if q['eligible']]
    assert len(eligible) == saved['eligible'] == 13711
    order = np.load(HERE / 'eligible-order.npy', allow_pickle=False)
    assert order.shape == (13711,)
    assert set(order.tolist()) == {q['id'] for q in eligible}
    observed = np.zeros((2, 57), dtype=int)
    for q in eligible:
        observed[q['half'], names.index(q['subject'])] += 1
    np.testing.assert_array_equal(counts, observed)
    retention = np.mean([q['layer_kept'] for q in eligible]) / spec['shape'][1]
    np.testing.assert_allclose(retention, saved['nt_retention'], atol=1e-7)
    nt = np.load(HERE / 'grids/nt-float64.npy', allow_pickle=False)
    assert nt.shape == (30, 57, 57) and np.isfinite(nt).all()
    for key in ('gap', 'within', 'between'):
        assert round(saved['nt'][key], 5) == round(other['mask'][key], 5)
    grids = []
    digests = set()
    manifest = load('random-record.json')
    assert len(manifest) == 10
    for i, record in enumerate(manifest):
        assert i == record['draw'] and len(record['layers']) == 30
        for layer, m in enumerate(record['layers'], 3):
            assert m['layer'] == layer and m['retention'] == .5
            assert len(bytes.fromhex(m['mask_sha256'])) == 32
            digests.add(m['mask_sha256'])
        grid = np.load(HERE / 'grids' / f'grid-{i:02}.npy', allow_pickle=False)
        assert grid.shape == nt.shape and np.isfinite(grid).all()
        assert np.max(np.abs(grid)) <= 1 + 1e-10
        # At half retention, r = 4 * intersection / width - 1.
        # Recover the total intersections over the two subject halves.
        totals = (grid + 1) * (spec['shape'][1] / 4) * np.outer(*counts)
        assert np.max(np.abs(totals - np.rint(totals))) < 1e-4
        grids.append(grid)
    assert len(digests) == load('audit.json')['unique_mask_hashes'] == 300
    result = comparison(nt, np.stack(grids), names)
    compare(result, saved)
    ratio = result['nt']['gap'] / result['random_mean']['gap']
    compare(ratio, load('scale.json')['nt_gap_over_random_gap'])
    assert sum(g > 0 for g in result['paired_subject_gaps']) == load('audit.json')['subjects_nt_higher']
    lo, hi = result['paired_ci95']
    print(f"MMLU control verified. NT ({retention:.2%}): {result['nt']['gap']:.5f}, "
          f"random (50.00%): {result['random_mean']['gap']:.5f}, "
          f"paired difference {result['nt_minus_random']:+.5f} [{lo:.5f}, {hi:.5f}]")


if __name__ == '__main__':
    verify()
