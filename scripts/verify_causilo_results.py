"""Verify every Causilo prediction, seed metric and aggregate before publication.

Run from the repository root: python scripts/verify_causilo_results.py
"""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import math
import statistics
import sys

import numpy as np
from sklearn.metrics import mean_squared_error, r2_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data_loading import discover_datasets, load_dataset


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(2**20), b''): h.update(chunk)
    return h.hexdigest()


def read_csv(path):
    with path.open(newline='', encoding='utf-8') as f: return list(csv.DictReader(f))


def close(a, b):
    assert math.isclose(float(a), float(b), rel_tol=1e-10, abs_tol=1e-12), (a, b)


def main(require_prior_baselines=False):
    folder = ROOT / 'results/Causilo15'
    config = discover_datasets(ROOT / 'datasets')
    names = sorted(config, key=lambda n: int(n.split('-', 1)[0]))
    assert len(names) == 30
    protocol_path = folder / 'protocol.json'
    protocol = json.loads(protocol_path.read_text())
    assert protocol['model'] == 'CausiloRegressor'
    assert protocol['packages']['causilo'] == '1.5.1'
    assert protocol['weights_version'] == '1.5'
    assert protocol['n_estimators'] == 8 and protocol['max_context'] is None
    assert protocol['runs'] == 10 and protocol['base_seed'] == 12345
    assert protocol['script_sha256'] == sha256(ROOT / 'benchmark_causilo.py')
    assert protocol['loader_sha256'] == sha256(ROOT / 'src/data_loading.py')
    from huggingface_hub import hf_hub_download
    for filename, digest in protocol['checkpoint_files_sha256'].items():
        p = Path(hf_hub_download(protocol['checkpoint_repository'], 'regressor/'+filename,
                                revision=protocol['checkpoint_revision'], local_files_only=True))
        assert sha256(p) == digest
    summary = {r['dataset_name']: r for r in read_csv(folder / 'Causilo15_summary.csv')}
    assert set(summary) == set(names)
    prior_counts = {'tabicl_input_files': 0, 'tabpfn_test_targets': 0}
    for name in names:
        _, _, _, truth, _ = load_dataset(name, dataset_config=config, datasets_root=ROOT / 'datasets')
        truth = np.asarray(truth, dtype=np.float64)
        path = folder / f'{name}_protocol.json'
        own = json.loads(path.read_text())
        assert own == {**protocol, 'dataset_files_sha256': {
            str(p.relative_to(ROOT)): sha256(p) for p in config[name].train_files + config[name].test_files}}
        prior = ROOT / 'results/TabICLv2' / f'{name}_protocol.json'
        if require_prior_baselines or prior.exists():
            previous_protocol = json.loads(prior.read_text())
            assert own['dataset_files_sha256'] == previous_protocol['dataset_files_sha256']
            prior_counts['tabicl_input_files'] += 1
        rows = read_csv(folder / f'{name}_runs.csv')
        assert len(rows) == 10 and [int(r['seed']) for r in rows] == list(range(12345, 12355))
        with np.load(folder / f'{name}_predictions.npz') as z:
            np.testing.assert_array_equal(z['seeds'], np.arange(12345, 12355))
            np.testing.assert_array_equal(z['y_true'], truth)
            predictions = z['y_pred'].copy()
        assert predictions.shape == (10, len(truth)) and np.isfinite(predictions).all()
        values = {'test_rmse': [], 'test_R2': [], 'wall_time_s': []}
        for i, row in enumerate(rows):
            seed = 12345+i
            assert int(row['run']) == i+1
            packet = folder / 'runs' / name / f'seed_{seed}'
            done = json.loads((packet / 'COMPLETE.json').read_text())
            assert done['seed'] == seed and done['run'] == i+1
            assert done['protocol_sha256'] == sha256(path)
            assert done['predictions_sha256'] == sha256(packet / 'predictions.npz')
            with np.load(packet / 'predictions.npz') as z:
                np.testing.assert_array_equal(z['y_true'], truth)
                np.testing.assert_array_equal(z['y_pred'], predictions[i])
            measured = {'test_rmse': np.sqrt(mean_squared_error(truth, predictions[i])),
                        'test_R2': r2_score(truth, predictions[i]), 'wall_time_s': done['wall_time_s']}
            for key, value in measured.items():
                assert math.isfinite(value)
                close(value, row[key]); close(value, done[key]); values[key].append(float(value))
            assert measured['wall_time_s'] > 0
        aggregate = read_csv(folder / f'{name}_metrics.csv')
        assert len(aggregate) == 1 and aggregate[0]['dataset_name'] == name
        for metric, mean_key, sd_key in [('test_rmse', 'test_rmse_mean', 'test_rmse_std'),
                                         ('test_R2', 'test_R2_mean', 'test_R2_std')]:
            for record in (aggregate[0], summary[name]):
                close(statistics.mean(values[metric]), record[mean_key])
                close(statistics.stdev(values[metric]), record[sd_key])
        close(statistics.mean(values['wall_time_s']), aggregate[0]['avg_wall_time_s'])
        legacy = read_csv(folder / f'{name}_preds.csv')
        np.testing.assert_allclose([float(r['y_pred']) for r in legacy], predictions[-1], rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose([float(r['y_true']) for r in legacy], truth, rtol=1e-12, atol=1e-12)
        # Confirm the previous baseline was scored on these same test targets.
        prior = ROOT / 'results/TabPFN35' / f'{name}_preds.csv'
        if require_prior_baselines or prior.exists():
            previous = read_csv(prior)
            np.testing.assert_allclose([float(r['y_true']) for r in previous if r['split'] == 'test'], truth, rtol=1e-12, atol=1e-12)
            prior_counts['tabpfn_test_targets'] += 1
    progress = json.loads((folder / 'progress.json').read_text())
    assert progress['status'] == 'complete' and set(progress['completed_datasets']) == set(names)
    artifacts = {p.name: sha256(p) for p in sorted(folder.glob('*_metrics.csv'))}
    artifacts.update({p.name: sha256(p) for p in sorted(folder.glob('*_runs.csv'))})
    result = {'status': 'passed', 'datasets': 30, 'runs': 300,
              'protocol_sha256': sha256(protocol_path), 'artifacts_sha256': artifacts,
              'prior_baseline_task_checks': prior_counts,
              'checks': ['all saved predictions reproduce metrics', 'sample SD and means match aggregates',
                         'checkpoint, code, loader and input fingerprints match',
                         'prior input and target identity checked whenever archived baseline outputs are available']}
    (folder / 'verification.json').write_text(json.dumps(result, indent=2)+'\n')
    print('Causilo verified: 30 tasks, 300 seeds, all prediction and metric checks passed.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--require-prior-baselines', action='store_true',
                        help='Require matching archived TabICL inputs and TabPFN test targets for all 30 tasks')
    main(parser.parse_args().require_prior_baselines)
