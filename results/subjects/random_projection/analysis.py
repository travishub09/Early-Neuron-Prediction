"""Locked top-half random control. No model or dataset access in these functions."""
import numpy as np
from ..stats import contrasts


def top_half(scores):
    """Select exactly half the columns by signed score. Stable index order at ties."""
    import torch
    width = scores.size(1)
    assert width % 2 == 0 and torch.isfinite(scores).all()
    k = width // 2
    cutoff = scores.kthvalue(k + 1, dim=1, keepdim=True).values
    high = scores > cutoff
    tied = scores == cutoff
    need = k - high.sum(1, keepdim=True, dtype=torch.int32)
    if (tied.sum(1, keepdim=True, dtype=torch.int32) == need).all():
        keep = high | tied
    else:
        keep = high | (tied & (tied.cumsum(1, dtype=torch.int32) <= need))
    assert (keep.sum(1, dtype=torch.int32) == k).all()
    return keep


def cross(keep, membership):
    """Cross-half question pairs by subject for exactly half-active binary rows."""
    import torch
    n = membership.size(0) // 2
    assert keep.size(0) == membership.size(1)
    counts = membership.sum(1, keepdim=True).double()
    assert (counts > 0).all()
    # At 50% retention, each centered, unit-norm vector is (2m-1)/sqrt(width).
    # Multiplying a binary indicator matrix by bits gives exact integer counts.
    totals = membership @ keep.to(torch.float32)
    means = 2. * totals.double() / counts - 1.
    return (means[:n] @ means[n:].T / keep.size(1)).cpu().numpy()


def comparison(nt_grid, random_grids, names):
    assert nt_grid.shape == (30, 57, 57) and random_grids.shape == (10, 30, 57, 57)
    nt = contrasts(nt_grid, names)
    rd = contrasts(random_grids.mean(0), names)
    rs = [contrasts(g, names) for g in random_grids]
    gaps = np.asarray([x['gap'] for x in rs])
    assert abs(gaps.mean() - rd['gap']) < 1e-12
    diff = np.subtract(nt['per_subject_gap'], rd['per_subject_gap'])
    assert abs(diff.mean() - (nt['gap']-rd['gap'])) < 1e-12
    idx = np.random.default_rng(20261221).integers(0, 57, (5000, 57))
    ci = np.quantile(diff[idx].mean(axis=1), [.025, .975])
    return dict(nt=nt, random_mean=rd, draws=rs, subjects=names, draw_gaps=gaps.tolist(),
                draw_sd=float(gaps.std(ddof=1)), draw_range=[float(gaps.min()), float(gaps.max())],
                nt_minus_random=float(diff.mean()), paired_ci95=ci.tolist(),
                paired_subject_gaps=diff.tolist(),
                paired_layer_gaps=np.subtract(nt['layer_gap'],rd['layer_gap']).tolist(),
                verdict='nt_larger' if ci[0]>0 else 'random_larger' if ci[1]<0 else 'unresolved')
