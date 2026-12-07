"""Resumable, fail-fast execution of CMR-PAtt, Caser, and controlled ablations.
Follows the exact two-LR validation selection (seed 14, dev-only) and three-seed
formal evaluation (seeds 14, 42, 2026) protocol used by all baseline runs.
"""
import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path


def stamp():
    return datetime.now(timezone.utc).isoformat()


def save_json(path, value):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2), encoding='utf-8')
    for attempt in range(40):
        try:
            temp.replace(path)
            return
        except PermissionError:
            if attempt == 39:
                raise
            time.sleep(0.25)


def check_existing_run(folder, expected, cmrpatt_hash, entry_hash):
    if not folder.exists():
        return None
    for name in ['config.json', 'results.json', 'best.pt', 'train.log']:
        if not (folder / name).exists():
            raise RuntimeError(f'Incomplete run directory requires inspection: {folder}')
    config = json.loads((folder / 'config.json').read_text(encoding='utf-8'))
    for key, value in expected.items():
        if config.get(key) != value:
            raise RuntimeError(f'Config mismatch in {folder.name} on {key}: {config.get(key)} != {value}')
    if expected['model'] == 'CMRPAtt' and config.get('cmrpatt_sha256') != cmrpatt_hash:
        raise RuntimeError(f'CMRPAtt source hash changed since {folder.name}')
    if config.get('entry_v2_sha256') != entry_hash:
        raise RuntimeError(f'Entry script hash changed since {folder.name}')
    if 'RUN_COMPLETED' not in (folder / 'train.log').read_text(encoding='utf-8'):
        raise RuntimeError(f'Missing RUN_COMPLETED marker: {folder}')
    result = json.loads((folder / 'results.json').read_text(encoding='utf-8'))
    if not math.isfinite(result['dev']['NDCG@20']):
        raise RuntimeError(f'Non-finite dev NDCG@20 in {folder}')
    if expected['stage'] == 'tune' and 'test' in result:
        raise RuntimeError(f'Tune run evaluated test split: {folder}')
    if expected['stage'] == 'final':
        if not math.isfinite(result['test']['NDCG@20']):
            raise RuntimeError(f'Non-finite test NDCG@20 in {folder}')
        for name in ['dev_predictions.npz', 'test_predictions.npz']:
            if not (folder / name).exists():
                raise RuntimeError(f'Missing prediction archive {name} in {folder}')
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--phase', choices=['main', 'ablations', 'all'], default='all')
    parser.add_argument('--timeout-seconds', type=int, default=3600)
    args = parser.parse_args()
    root = args.root.resolve()

    frozen_paths = [
        root / 'implementation/CMRPAtt.py',
        root / 'scripts/run_v2_entry.py',
        root / 'scripts/diversity_metrics.py',
    ]
    frozen = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in frozen_paths}
    cmrpatt_hash = frozen[str(root / 'implementation/CMRPAtt.py')]
    entry_hash = frozen[str(root / 'scripts/run_v2_entry.py')]

    datasets = [
        ('grocery', 'Grocery_and_Gourmet_Food', root / 'sources/ReChorus/data'),
        ('ml1m', 'ML_1MTOPK', root / 'data/processed'),
    ]
    main_models = [
        ('cmrpatt', 'CMRPAtt', [], {}),
        ('caser', 'Caser', [], {}),
    ]
    ablation_models = [
        ('cmrpatt_no3dpp', 'CMRPAtt', ['--order_mix', '0.0'], {'order_mix': 0.0}),
        ('cmrpatt_novarrec', 'CMRPAtt', ['--temp_scale', '0', '--l2_norm', '0', '--max_gamma', '0.0'],
         {'temp_scale': 0, 'l2_norm': 0, 'max_gamma': 0.0}),
        ('cmrpatt_norelpool', 'CMRPAtt', ['--rev_pos', '0', '--dual_pool', '0'],
         {'rev_pos': 0, 'dual_pool': 0}),
        ('cmrpatt_bpronly', 'CMRPAtt', ['--cl_weight', '0.0'], {'cl_weight': 0.0}),
    ]

    state_path = root / 'planning/v2_queue_status.json'
    lr_path = root / 'planning/v2_selected_learning_rates.json'
    selections = json.loads(lr_path.read_text(encoding='utf-8')) if lr_path.exists() else {}
    state = {
        'status': 'running',
        'pid': os.getpid(),
        'phase': args.phase,
        'started_utc': stamp(),
        'completed_runs': [],
        'active_run': None,
        'frozen_code': frozen,
    }
    save_json(state_path, state)
    child = None

    def execute_one(stage, ds_short, dataset, data_path, short, model_cls, extra_cli, extra_cfg, lr, seed):
        nonlocal child
        for p_str, digest in frozen.items():
            if hashlib.sha256(Path(p_str).read_bytes()).hexdigest() != digest:
                raise RuntimeError(f'Frozen file modified during queue: {p_str}')
        tag = '1e3' if lr == 0.001 else '1e4'
        name = f'tune_{ds_short}_{short}_lr{tag}_s{seed}' if stage == 'tune' else f'final_{ds_short}_{short}_s{seed}'
        folder = root / 'runs' / name
        expected = {
            'stage': stage,
            'dataset': dataset,
            'model': model_cls,
            'lr': lr,
            'random_seed': seed,
            'epoch': 50,
            'batch_size': 256,
            'history_max': 30,
            'dropout': 0.3,
            'emb_size': 64,
            'early_stop': 10,
        }
        if model_cls == 'CMRPAtt':
            expected.update(
                num_layers=1, patt_lambda=4.0, order_mix=0.5,
                temp_scale=1, l2_norm=1, max_gamma=0.12,
                rev_pos=1, dual_pool=1, cl_weight=0.5, cl_temp=1.0,
            )
        expected.update(extra_cfg)

        result = check_existing_run(folder, expected, cmrpatt_hash, entry_hash)
        state.update(active_run=name, updated_utc=stamp())
        save_json(state_path, state)

        if result is None:
            cmd = [
                sys.executable, str(root / 'scripts/run_v2_entry.py'),
                '--root', str(root), '--path', str(data_path), '--dataset', dataset,
                '--model', model_cls, '--run-name', name, '--stage', stage,
                '--epoch', '50', '--lr', str(lr), '--random-seed', str(seed),
            ] + extra_cli
            print(f'START {name}', flush=True)
            console_path = root / 'planning' / f'{name}.console.log'
            with console_path.open('w', encoding='utf-8') as console:
                child = subprocess.Popen(
                    cmd, stdout=console, stderr=subprocess.STDOUT,
                    cwd=root, env={**os.environ, 'PYTHONIOENCODING': 'utf-8'},
                )
                t0 = time.monotonic()
                while child.poll() is None:
                    elapsed = time.monotonic() - t0
                    state.update(child_pid=child.pid, elapsed_seconds=round(elapsed, 1), updated_utc=stamp())
                    save_json(state_path, state)
                    if elapsed > args.timeout_seconds:
                        child.kill()
                        child.wait()
                        raise TimeoutError(name)
                    time.sleep(8)
                if child.returncode != 0:
                    raise RuntimeError(f'Run failed ({child.returncode}): {name}; see {console_path}')
            result = check_existing_run(folder, expected, cmrpatt_hash, entry_hash)

        state['completed_runs'].append(name)
        state.update(active_run=None, updated_utc=stamp())
        save_json(state_path, state)
        dev_ndcg = result['dev']['NDCG@20']
        test_str = f" test_NDCG@20={result['test']['NDCG@20']:.4f}" if 'test' in result else ''
        print(f'DONE {name}: dev_NDCG@20={dev_ndcg:.4f}{test_str} ({result["elapsed_seconds"]:.1f}s)', flush=True)
        return result

    try:
        if args.phase in ('main', 'all'):
            for ds_short, dataset, data_path in datasets:
                for short, model_cls, extra_cli, extra_cfg in main_models:
                    candidates = [
                        (lr, execute_one('tune', ds_short, dataset, data_path, short, model_cls, extra_cli, extra_cfg, lr, 14))
                        for lr in [0.001, 0.0001]
                    ]
                    chosen = max(candidates, key=lambda x: x[1]['dev']['NDCG@20'])[0]
                    selections[f'{dataset}/{short}'] = chosen
                    save_json(lr_path, selections)
            for ds_short, dataset, data_path in datasets:
                for short, model_cls, extra_cli, extra_cfg in main_models:
                    chosen_lr = selections[f'{dataset}/{short}']
                    for seed in [14, 42, 2026]:
                        execute_one('final', ds_short, dataset, data_path, short, model_cls, extra_cli, extra_cfg, chosen_lr, seed)

        if args.phase in ('ablations', 'all'):
            for ds_short, dataset, data_path in datasets:
                base_lr = selections[f'{dataset}/cmrpatt']
                for short, model_cls, extra_cli, extra_cfg in ablation_models:
                    for seed in [14, 42, 2026]:
                        execute_one('final', ds_short, dataset, data_path, short, model_cls, extra_cli, extra_cfg, base_lr, seed)

        state.update(status='completed', active_run=None, finished_utc=stamp())
        save_json(state_path, state)
        print(f'V2_SUITE_COMPLETED ({args.phase})', flush=True)
    except BaseException as exc:
        if child is not None and child.poll() is None:
            child.terminate()
            child.wait()
        state.update(status='failed', error=repr(exc), finished_utc=stamp())
        save_json(state_path, state)
        raise


if __name__ == '__main__':
    main()
