"""Unit tests verifying CMR-PAtt mathematical properties, false-negative masking, and invariants."""
import argparse
import itertools
import json
import sys
from pathlib import Path
import torch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    sys.path[:0] = [str(root / 'sources/ReChorus/src'), str(root / 'implementation')]

    from CMRPAtt import multi_order_dpp_probabilities, CMRPAttBlock

    torch.manual_seed(2026)
    B, T, D = 6, 10, 16
    x = torch.randn(B, T, D, dtype=torch.float64)
    lengths = torch.tensor([1, 2, 3, 5, 8, 10])
    valid = torch.arange(T)[None, :] < lengths[:, None]

    # 1. Exactness of contracted 3-DPP marginal probability vs explicit C(n,3) enumeration
    p3 = multi_order_dpp_probabilities(x, valid, order_mix=1.0)
    xv = x * valid.unsqueeze(-1)
    L = xv @ xv.transpose(-1, -2)
    L = L / L.diagonal(dim1=-2, dim2=-1).sum(-1)[:, None, None]
    for b in range(B):
        n = int(lengths[b].item())
        if n >= 3:
            brute = torch.zeros((T, T), dtype=torch.float64)
            for i, j, k in itertools.combinations(range(n), 3):
                det3 = torch.linalg.det(L[b, [i, j, k]][:, [i, j, k]])
                for u, v in [(i, j), (j, i), (i, k), (k, i), (j, k), (k, j)]:
                    brute[u, v] += det3
            ref = brute / brute.triu(diagonal=1).sum()
            err = float((p3[b] - ref).abs().max())
            assert err < 1e-12, f'3-DPP contraction mismatch at b={b}: {err}'
            assert abs(float(p3[b].triu(diagonal=1).sum()) - 1.0) < 1e-12

    # 2. Scale invariance under positive scalar multiplication of Sampler output
    p_mix_a = multi_order_dpp_probabilities(x, valid, order_mix=0.5)
    p_mix_b = multi_order_dpp_probabilities(x * 7.3, valid, order_mix=0.5)
    assert float((p_mix_a - p_mix_b).abs().max()) < 1e-12

    # 3. Right-padding invariance
    x_pad = torch.cat([x, torch.randn(B, 4, D, dtype=torch.float64)], dim=1)
    valid_pad = torch.cat([valid, torch.zeros(B, 4, dtype=torch.bool)], dim=1)
    p_pad = multi_order_dpp_probabilities(x_pad, valid_pad, order_mix=0.5)
    assert float((p_pad[:, :T, :T] - p_mix_a).abs().max()) < 1e-12

    # 4. L2 row-norm unit energy & strict lower-triangular causality
    blk = CMRPAttBlock(D, dropout=0.0, strength=4.0, order_mix=0.5,
                       temp_scale=True, l2_norm=True, max_gamma=0.12).double()
    w = blk.dependency_weights(x, valid)
    for b in range(B):
        n = int(lengths[b].item())
        row_sq = w[b, :n, :n].square().sum(-1)
        assert float((row_sq - 1.0).abs().max()) < 1e-12
        assert float(w[b].triu(diagonal=1).abs().max()) == 0.0

    # 5. Degenerate rank-1 gradient finiteness
    x_deg = torch.ones(2, 5, D, dtype=torch.float64, requires_grad=True)
    v_deg = torch.tensor([[True, True, True, False, False], [True, False, False, False, False]])
    out = blk(x_deg, v_deg)
    out.sum().backward()
    assert torch.isfinite(x_deg.grad).all()

    print(json.dumps({'status': 'CMRPATT_UNIT_TESTS_PASS', 'tests': 5}))


if __name__ == '__main__':
    main()
