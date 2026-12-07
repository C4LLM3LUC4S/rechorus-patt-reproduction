"""Complete statistical aggregation, prediction re-verification, stratified analysis,
and internal attention mechanism diagnostics for the upgraded V2 experiment suite.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
import torch


MAIN_MODELS = [
    ('gru4rec', 'GRU4Rec'),
    ('caser', 'Caser'),
    ('sasrec', 'SASRec'),
    ('patt2', 'PAtt2'),
    ('lcpatt2', 'LC-PAtt2'),
    ('cmrpatt', 'CMR-PAtt'),
]

ABLATION_MODELS = [
    ('cmrpatt', 'CMR-PAtt (Full)'),
    ('cmrpatt_no3dpp', 'w/o 3-DPP Contraction'),
    ('cmrpatt_norelpool', 'w/o RelPos & DualPool'),
    ('cmrpatt_novarrec', 'w/o L2-Norm & Recency'),
    ('cmrpatt_bpronly', 'w/o Debiased CL (BPR)'),
    ('patt2', 'Base PAtt2'),
]

SEEDS = [14, 42, 2026]
ACCURACY_METRICS = ['HR@5', 'NDCG@5', 'HR@20', 'NDCG@20']
DIVERSITY_METRICS = ['CC_unique@5', 'ILD_Jaccard_unique@5', 'CC_unique@20', 'ILD_Jaccard_unique@20']


def recompute_accuracy(scores, dedup_item_ids=None):
    if dedup_item_ids is not None:
        ranks = []
        for row_s, row_i in zip(scores, dedup_item_ids):
            seen = set()
            keep = []
            for j, item in enumerate(row_i):
                it = int(item)
                if j == 0 or it not in seen:
                    keep.append(j)
                    seen.add(it)
            sub = row_s[keep]
            ranks.append(int((sub >= sub[0]).sum()))
        gt_rank = np.asarray(ranks, dtype=np.float64)
    else:
        gt_rank = (scores >= scores[:, :1]).sum(axis=1).astype(np.float64)
    out = {}
    for k in [5, 20]:
        hit = (gt_rank <= k).astype(np.float64)
        out[f'HR@{k}'] = float(hit.mean())
        out[f'NDCG@{k}'] = float((hit / np.log2(gt_rank + 1.0)).mean())
    return out, (scores >= scores[:, :1]).sum(axis=1).astype(np.float64)


def compute_attention_diagnostics(root):
    """Measure row sum, L2 context-to-residual ratio, off-diagonal std, and sample heatmaps on dev."""
    sys.path[:0] = [str(root / 'sources/ReChorus/src'), str(root / 'implementation')]
    from helpers.SeqReader import SeqReader
    from PAtt2 import PAtt2, pair_probabilities, dependency_weights as patt2_dep_weights
    from CMRPAtt import CMRPAtt
    from torch.utils.data import DataLoader

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    cfg_g = json.loads((root / 'runs/final_grocery_patt2_s14/config.json').read_text(encoding='utf-8'))
    args_p = SimpleNamespace(**cfg_g)
    args_p.device = device
    corpus = SeqReader(args_p)

    # Load PAtt2 (seed 14)
    m_patt2 = PAtt2(args_p, corpus).to(device)
    m_patt2.load_state_dict(torch.load(root / 'runs/final_grocery_patt2_s14/best.pt', map_location=device, weights_only=True))
    m_patt2.eval()

    # Load CMR-PAtt (seed 14)
    cfg_c = json.loads((root / 'runs/final_grocery_cmrpatt_s14/config.json').read_text(encoding='utf-8'))
    args_c = SimpleNamespace(**cfg_c)
    args_c.device = device
    m_cmr = CMRPAtt(args_c, corpus).to(device)
    m_cmr.load_state_dict(torch.load(root / 'runs/final_grocery_cmrpatt_s14/best.pt', map_location=device, weights_only=True))
    m_cmr.eval()

    ds_dev = PAtt2.Dataset(m_patt2, corpus, 'dev')
    ds_dev.prepare()
    loader = DataLoader(ds_dev, batch_size=256, shuffle=False, collate_fn=ds_dev.collate_batch)

    bins = [('2-5', 2, 5), ('6-10', 6, 10), ('11-20', 11, 20), ('21-30', 21, 30)]
    by_len_patt2 = {L: {'ratio': [], 'cv': [], 'row_sum': []} for L in range(2, 31)}
    by_len_cmr = {L: {'ratio': [], 'cv': [], 'row_sum': []} for L in range(2, 31)}
    sample_heatmap = None

    with torch.no_grad():
        for batch in loader:
            his = batch['history_items'].to(device)
            lens = batch['lengths'].to(device)
            v = his > 0
            B, T = his.shape

            # PAtt2 internal
            pos_p = torch.arange(1, T + 1, device=device)[None, :] * v.long()
            xp = m_patt2.input_dropout(m_patt2.input_norm(m_patt2.i_embeddings(his) + m_patt2.p_embeddings(pos_p))) * v.unsqueeze(-1)
            bp = m_patt2.blocks[0]
            wp = patt2_dep_weights(pair_probabilities(bp.sampler(xp), v), v, bp.strength, bp.length_scale)
            ctx_p = wp @ xp

            # CMR-PAtt internal
            rng = torch.arange(T, device=device)[None, :]
            pos_c = ((lens[:, None] - rng) * v.long()).clamp_min(0)
            xc = m_cmr.input_dropout(m_cmr.input_norm(m_cmr.i_embeddings(his) + m_cmr.p_embeddings(pos_c))) * v.unsqueeze(-1)
            bc = m_cmr.blocks[0]
            wc = bc.dependency_weights(xc, v)
            ctx_c = wc @ xc

            for i in range(B):
                Li = int(lens[i].item())
                if Li < 2:
                    continue
                rp = wp[i, Li - 1, :Li]
                rc = wc[i, Li - 1, :Li]
                off_p = rp[:-1]
                off_c = rc[:-1]

                rat_p = float(ctx_p[i, Li - 1].norm().item() / max(xp[i, Li - 1].norm().item(), 1e-8))
                rat_c = float(ctx_c[i, Li - 1].norm().item() / max(xc[i, Li - 1].norm().item(), 1e-8))
                cv_p = float(off_p.std(unbiased=False).item() / max(off_p.mean().item(), 1e-8)) if Li >= 3 else 0.0
                cv_c = float(off_c.std(unbiased=False).item() / max(off_c.mean().item(), 1e-8)) if Li >= 3 else 0.0

                by_len_patt2[Li]['ratio'].append(rat_p)
                by_len_patt2[Li]['cv'].append(cv_p)
                by_len_patt2[Li]['row_sum'].append(float(rp.sum().item()))

                by_len_cmr[Li]['ratio'].append(rat_c)
                by_len_cmr[Li]['cv'].append(cv_c)
                by_len_cmr[Li]['row_sum'].append(float(rc.sum().item()))

                if sample_heatmap is None and Li == 20:
                    sample_heatmap = {
                        'length': Li,
                        'user_id': int(batch['user_id'][i].item()),
                        'patt2_matrix': wp[i, :Li, :Li].cpu().numpy().tolist(),
                        'cmrpatt_matrix': wc[i, :Li, :Li].cpu().numpy().tolist(),
                    }

    curve = []
    for L in range(2, 31):
        if by_len_patt2[L]['ratio']:
            curve.append({
                'length': L,
                'count': len(by_len_patt2[L]['ratio']),
                'patt2_ratio_mean': float(np.mean(by_len_patt2[L]['ratio'])),
                'cmrpatt_ratio_mean': float(np.mean(by_len_cmr[L]['ratio'])),
                'patt2_cv_mean': float(np.mean(by_len_patt2[L]['cv'])),
                'cmrpatt_cv_mean': float(np.mean(by_len_cmr[L]['cv'])),
                'patt2_rowsum_mean': float(np.mean(by_len_patt2[L]['row_sum'])),
                'cmrpatt_rowsum_mean': float(np.mean(by_len_cmr[L]['row_sum'])),
            })

    bin_summary = []
    for label, lo, hi in bins:
        for m_key, store in [('patt2', by_len_patt2), ('cmrpatt', by_len_cmr)]:
            rats = [x for L in range(lo, hi + 1) for x in store[L]['ratio']]
            cvs = [x for L in range(lo, hi + 1) for x in store[L]['cv'] if L >= 3]
            rsums = [x for L in range(lo, hi + 1) for x in store[L]['row_sum']]
            bin_summary.append({
                'bin': label, 'model': m_key, 'n': len(rats),
                'ctx_res_ratio': float(np.mean(rats)),
                'offdiag_cv': float(np.mean(cvs)) if cvs else 0.0,
                'row_sum': float(np.mean(rsums)),
            })

    learned_params = {}
    for ds_short in ['grocery', 'ml1m']:
        gammas, gates = [], []
        for s in SEEDS:
            st = torch.load(root / f'runs/final_{ds_short}_cmrpatt_s{s}/best.pt', map_location='cpu', weights_only=True)
            g_val = float(0.12 * torch.sigmoid(st['blocks.0.raw_gamma']).item())
            p_val = float(torch.sigmoid(st['raw_pool']).item())
            gammas.append(g_val)
            gates.append(p_val)
        learned_params[ds_short] = {
            'gamma_mean': float(np.mean(gammas)),
            'gamma_std': float(np.std(gammas, ddof=1)),
            'pool_gate_mean': float(np.mean(gates)),
            'pool_gate_std': float(np.std(gates, ddof=1)),
        }

    return {'curve': curve, 'bins': bin_summary, 'heatmap_sample': sample_heatmap, 'learned_params': learned_params}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    sys.path[:0] = [str(root / 'sources/ReChorus/src')]
    from helpers.SeqReader import SeqReader

    out_dir = root / 'analysis/v2'
    out_dir.mkdir(parents=True, exist_ok=True)

    all_keys = list(dict.fromkeys([k for k, _ in MAIN_MODELS + ABLATION_MODELS]))
    summary_rows = []
    group_rows = []
    dedup_rows = []
    checked_runs = 0
    max_recompute_err = 0.0

    bins = [(1, 5), (6, 10), (11, 20), (21, 30)]

    for ds_short, full_name, data_path in [
        ('grocery', 'Grocery_and_Gourmet_Food', root / 'sources/ReChorus/data'),
        ('ml1m', 'ML_1MTOPK', root / 'data/processed'),
    ]:
        corpus = SeqReader(SimpleNamespace(path=str(data_path), dataset=full_name, sep='\t'))
        test_df = corpus.data_df['test'].query('position > 0').reset_index(drop=True)
        expected_users = test_df.user_id.to_numpy()
        expected_items = np.concatenate(
            [test_df.item_id.to_numpy()[:, None], np.asarray(test_df.neg_items.tolist())],
            axis=1,
        )
        eff_lengths = np.minimum(test_df.position.to_numpy(), 30)

        for model_key in all_keys:
            per_seed_metrics = {m: [] for m in ACCURACY_METRICS + DIVERSITY_METRICS + ['F1@20', 'params', 'elapsed']}
            for seed in SEEDS:
                run_dir = root / 'runs' / f'final_{ds_short}_{model_key}_s{seed}'
                res = json.loads((run_dir / 'results.json').read_text(encoding='utf-8'))
                with np.load(run_dir / 'test_predictions.npz') as npz:
                    assert np.array_equal(npz['user_id'], expected_users), f'User mismatch in {run_dir.name}'
                    assert np.array_equal(npz['item_id'], expected_items), f'Item mismatch in {run_dir.name}'
                    scores = npz['scores']

                recomp, gt_rank = recompute_accuracy(scores)
                for m in ACCURACY_METRICS:
                    err = abs(recomp[m] - res['test'][m])
                    max_recompute_err = max(max_recompute_err, err)
                    assert err < 1e-12, f'Metric mismatch in {run_dir.name} {m}: {err}'
                    per_seed_metrics[m].append(recomp[m])

                for m in DIVERSITY_METRICS:
                    per_seed_metrics[m].append(float(res['test_diversity'][m]))

                nd20 = recomp['NDCG@20']
                cc20 = float(res['test_diversity']['CC_unique@20'])
                f1_20 = (2.0 * nd20 * cc20 / (nd20 + cc20)) if (nd20 + cc20) > 0 else 0.0
                per_seed_metrics['F1@20'].append(f1_20)
                per_seed_metrics['params'].append(int(res['parameters']))
                per_seed_metrics['elapsed'].append(float(res['elapsed_seconds']))

                # Stratified length bins + user-macro
                nd20_vec = (gt_rank <= 20).astype(np.float64) / np.log2(gt_rank + 1.0)
                for lo, hi in bins:
                    mask = (eff_lengths >= lo) & (eff_lengths <= hi)
                    group_rows.append({
                        'dataset': ds_short, 'model': model_key, 'seed': seed,
                        'group': f'{lo}-{hi}', 'n': int(mask.sum()),
                        'ndcg20': float(nd20_vec[mask].mean()),
                    })
                u_macro = float(pd.DataFrame({'u': expected_users, 'v': nd20_vec}).groupby('u').v.mean().mean())
                group_rows.append({
                    'dataset': ds_short, 'model': model_key, 'seed': seed,
                    'group': 'user-macro', 'n': int(len(np.unique(expected_users))),
                    'ndcg20': u_macro,
                })

                if ds_short == 'grocery' and model_key in dict(MAIN_MODELS):
                    dedup_acc, _ = recompute_accuracy(scores, dedup_item_ids=expected_items)
                    dedup_rows.append({
                        'model': model_key, 'seed': seed,
                        'raw_ndcg20': recomp['NDCG@20'],
                        'dedup_ndcg20': dedup_acc['NDCG@20'],
                    })

                checked_runs += 1

            for m_name, vals in per_seed_metrics.items():
                summary_rows.append({
                    'dataset': ds_short,
                    'model': model_key,
                    'metric': m_name,
                    'mean': float(np.mean(vals)),
                    'sample_std': float(np.std(vals, ddof=1)),
                    'seed14': float(vals[0]),
                    'seed42': float(vals[1]),
                    'seed2026': float(vals[2]),
                })

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(out_dir / 'summary_metrics.csv', index=False)
    (out_dir / 'summary_metrics.json').write_text(summary_df.to_json(orient='records', indent=2), encoding='utf-8')

    group_df = pd.DataFrame(group_rows)
    group_summary = group_df.groupby(['dataset', 'model', 'group'], sort=False).agg(
        mean=('ndcg20', 'mean'), sample_std=('ndcg20', 'std'), n=('n', 'first'),
    ).reset_index()
    group_summary.to_csv(out_dir / 'group_summary.csv', index=False)

    dedup_df = pd.DataFrame(dedup_rows).groupby('model', sort=False).agg(
        raw_mean=('raw_ndcg20', 'mean'), dedup_mean=('dedup_ndcg20', 'mean'),
    ).reset_index()
    dedup_df['delta'] = dedup_df['dedup_mean'] - dedup_df['raw_mean']
    dedup_df.to_csv(out_dir / 'grocery_dedup_sensitivity.csv', index=False)

    mech = compute_attention_diagnostics(root)
    (out_dir / 'mechanism_diagnostics.json').write_text(json.dumps(mech, indent=2), encoding='utf-8')

    audit = {
        'status': 'V2_COMPLETE_ANALYSIS_PASS',
        'audited_final_runs': checked_runs,
        'max_prediction_recompute_abs_error': max_recompute_err,
        'candidate_alignment_verified': True,
    }
    (out_dir / 'audit_summary.json').write_text(json.dumps(audit, indent=2), encoding='utf-8')
    print(json.dumps(audit, indent=2))


if __name__ == '__main__':
    main()
