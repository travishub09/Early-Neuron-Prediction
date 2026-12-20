"""All cross-half question pairs by dot products of mean unit-norm profiles."""
import numpy as np

def summarize(grid, seed=20261220):
    n=grid.shape[0]
    assert grid.shape==(n,n) and n>1 and np.isfinite(grid).all()
    match=np.diag(grid)
    rest=(grid.sum(1)+grid.sum(0)-2*match)/(2*(n-1))
    gaps=match-rest
    rng=np.random.default_rng(seed)
    perms=np.stack([rng.permutation(n) for _ in range(9999)])
    vals=grid[np.arange(n),perms].mean(1)
    null=vals-(grid.sum()-n*vals)/(n*(n-1))
    rng=np.random.default_rng(20261221)
    draws=rng.integers(0,n,(5000,n))
    def ci(x):return np.quantile(x[draws].mean(1),[.025,.975]).tolist()
    return dict(within=float(match.mean()),between=float(rest.mean()),gap=float(gaps.mean()),
        within_ci=ci(match),between_ci=ci(rest),gap_ci=ci(gaps),
        permutation_p=float((1+(null>=gaps.mean()-1e-12).sum())/10000),
        per_subject_gap=gaps.tolist(),per_subject_same=match.tolist(),per_subject_other=rest.tolist(),
        subjects_positive=int(sum(gaps>0)))

def contrasts(matrix, names):
    # matrix [representation step, subject in half A, subject in half B].
    raw=matrix.mean(0)
    sym=(raw+raw.T)/2
    diagonal=np.diagonal(matrix,axis1=1,axis2=2).mean(1)
    n=len(names)
    other=(matrix.sum((1,2))-diagonal*n)/(n*(n-1))
    result=summarize(raw)
    result.update(layer_within=diagonal.tolist(),layer_between=other.tolist(),
                  layer_gap=(diagonal-other).tolist(),matrix=sym.tolist(),
                  college_physics_math=float(sym[names.index('college_physics'),names.index('college_mathematics')]))
    return result
