"""Projection stage for callers who have computed their own layer-2 states.

Only the saved-grid verifier is CPU-only. Replaying the original random stream
requires the PyTorch CUDA environment specified in protocol.json.
"""
from pathlib import Path
import gzip
import hashlib
import json

import numpy as np
from .analysis import top_half, cross

HERE = Path(__file__).resolve().parent


def project(states_by_id, device='cuda'):
    """Yield a cross-half grid and layer-level mask digests per random draw.

    Supply a mapping from public integer item ID to its 4096-element residual
    at the final colon, after the second Mistral block. All projection matrices
    are drawn sequentially from a single generator, independently of the text.
    """
    import torch
    cfg = json.loads((HERE / 'protocol.json').read_text())['random_control']
    ids = np.load(HERE / 'eligible-order.npy', allow_pickle=False).tolist()
    with gzip.open(HERE.parent / 'question-only/observations.json.gz', 'rt') as stream:
        index = {q['id']: q for q in json.load(stream)}
    names = cfg['subjects']
    width, units = cfg['shape']
    keys = [index[i]['half'] * len(names) + names.index(index[i]['subject']) for i in ids]
    X = torch.stack([torch.as_tensor(states_by_id[i], dtype=torch.float32) for i in ids])
    X = X.to(device).contiguous()
    assert X.shape == (len(ids), width) and torch.isfinite(X).all()
    groups = torch.nn.functional.one_hot(torch.tensor(keys, device=device), 2*len(names)).T.contiguous().float()
    assert groups.sum(1).tolist() == [n for row in cfg['counts'] for n in row]
    rng = torch.Generator(device=device).manual_seed(cfg['random_seed'])
    for draw in range(cfg['replicates']):
        grid, layers = [], []
        with torch.no_grad():
            previous = torch.backends.cuda.matmul.allow_tf32
            try:
                torch.backends.cuda.matmul.allow_tf32 = False
                for layer in range(3, 33):
                    w = torch.randn((width, units), device=device, generator=rng, dtype=torch.float32)
                    mask = top_half(X @ w)
                    grid.append(cross(mask, groups))
                    bits = np.packbits(mask.cpu().numpy(), axis=1)
                    layers.append(dict(layer=layer, retention=mask.sum().item()/mask.numel(),
                                       mask_sha256=hashlib.sha256(bits.tobytes()).hexdigest()))
                    del w, mask
            finally:
                torch.backends.cuda.matmul.allow_tf32 = previous
        yield np.stack(grid), dict(draw=draw, layers=layers)
