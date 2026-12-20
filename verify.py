"""Offline replay of reported statistics, with no model or network access."""
from pathlib import Path
import gzip
import hashlib
import json
import subprocess
import sys

import numpy as np
from results.subjects.stats import contrasts
from results.subjects.random_projection.check import verify as verify_random_projection

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'results'
SEEDS = (20261203, 20261216, 20261217)


def load(path):
    if path.suffix == '.gz':
        with gzip.open(path, 'rt') as stream:
            return json.load(stream)
    return json.loads(path.read_text())


def near(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=1e-7, atol=1e-7)


def check_interval(observations, summary, draws):
    """Bootstrap whole questions, with a common draw across all paired seeds."""
    a = np.asarray(observations, dtype=float).reshape(1319, -1)
    per_seed = a.mean(0) * 100
    near(per_seed, summary['individual'])
    near(per_seed.mean(), summary['mean'])
    if len(per_seed) > 1:
        near(per_seed.std(ddof=1), summary['sample_sd'])
    x = a.mean(1) * 100
    rng = np.random.default_rng(20261202)
    values = np.concatenate([
        x[rng.integers(len(x), size=(min(128, draws-i), len(x)))].mean(1)
        for i in range(0, draws, 128)
    ])
    near(np.quantile(values, [.025, .975]), summary['paired_ci95'])


def depth(folder):
    base = DATA / folder
    data = load(base / 'questions.json.gz')
    saved = load(base / 'analysis.json')
    assert set(data) == set(saved['arms'])
    ids = [q['document'] for q in data['dense']]
    assert len(set(ids)) == len(ids) == 1319
    acc = {}
    for name, rows in data.items():
        assert [q['document'] for q in rows] == ids
        assert all(q['accuracy'] in (0, 1) for q in rows)
        acc[name] = np.array([q['accuracy'] for q in rows], dtype=float)
        expected = saved['arms'][name]
        near(100 * acc[name].mean(), expected['accuracy_pct']['mean'])
        den = sum(q['scored_executions'] for q in rows)
        for key, field in [('kept_sum','retention_pct'),('suffix_sum','suffix_pct'),('prefix_sum','prefix_pct')]:
            if field in expected:
                near(100 * sum(q[key] for q in rows) / den, expected[field])
    if folder == 'fixed-targets':
        # Table 9 uses suffix_pct, not the aggregate across layers 3 through 28.
        for name, expected in saved['contrasts'].items():
            a, b = name.split(' minus ')
            check_interval(acc[a]-acc[b], expected, 2000)
        near(saved['primary']['mean'], saved['contrasts']['d16-current minus d02-current']['mean'])
    else:
        gaps = {}
        previous = load(DATA/'transfer/data/qwen-gsm8k.json.gz')
        for d in ('d02','d04','d08','d16'):
            for arm in ('math','general'):
                for seed in SEEDS:
                    key = f'{arm}-{seed}'
                    if d == 'd02':
                        q = sorted(previous[key], key=lambda r:r['document'])
                        assert [r['document'] for r in q] == ids
                        near([r['accuracy'] for r in q], acc[d+'-'+key])
            gaps[d] = np.column_stack([acc[f'{d}-math-{s}'] - acc[f'{d}-general-{s}'] for s in SEEDS])
            check_interval(gaps[d], saved['contrasts'][d+' paired mean'], 10000)
            if d != 'd02':
                check_interval(gaps[d]-gaps['d02'], saved['contrasts'][d+' interaction'], 10000)
        near(saved['primary']['mean'], saved['contrasts']['d16 interaction']['mean'])
    print(folder, 'verified, primary difference in pp', round(saved['primary']['mean'], 2))


def subjects():
    paired = []
    for mode in ('five-shot', 'question-only'):
        p = DATA/'subjects'/mode
        summary = load(p/'summary.json')
        rows = load(p/'observations.json.gz')
        paired.append([(q['id'], q['subject'], q['eligible'], q.get('half')) for q in rows])
        assert len(rows) == len({r['id'] for r in rows}) == 14042
        selected = [q for q in rows if q['eligible']]
        assert len(selected) == summary['eligible'] == 13711
        counts = np.zeros((2,57), dtype=int)
        for q in selected:
            counts[q['half'], summary['subjects'].index(q['subject'])] += 1
        near(counts, summary['counts'])
        near(np.mean([q['layer_kept'] for q in selected])/14336, summary['retention_unique'])
        near(np.mean([q['accuracy'] for q in rows]), summary['accuracy'])
        for field in ('mask','block1','block2'):
            grid = np.load(p/(field+'.npy'), allow_pickle=False)
            assert grid.shape == (30,57,57)
            for k, v in contrasts(grid, summary['subjects']).items():
                near(v, summary[field][k])
        print(mode, 'verified, MMLU mask gap', round(summary['mask']['gap'], 5))
    assert paired[0] == paired[1]


def main():
    if not __debug__:
        raise RuntimeError('Run without -O so that assertions are enabled.')
    manifest = ROOT/'SHA256SUMS'
    if manifest.exists():
        for line in manifest.read_text().splitlines():
            digest, path = line.split('  ',1)
            assert hashlib.sha256((ROOT/path).read_bytes()).hexdigest() == digest, path
    for script in ('base/verify.py','transfer/check.py'):
        subprocess.run([sys.executable,'-B',str(DATA/script)],cwd=DATA/Path(script).parent,check=True)
    depth('fixed-targets')
    depth('depth-adaptation')
    subjects()
    verify_random_projection()
    print('All offline checks passed.')


if __name__ == '__main__':
    main()
