"""Reproduce two exploratory checks for R6 using the original Kaggle results.

Run with Python, pandas and numpy. Pass the directory containing the P0 and
P1 result ZIPs as the first argument, defaulting to the project's parent.
The manifest is from revision_ot_diagnostics/evidence. No retraining.
"""
import sys
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
SEEDS = range(41001, 41006)


def contrasts(acc):
    # Dimensions: replicate, condition, paired seed, group. Re-rank every draw.
    ordered = np.sort(acc, axis=-1)
    metrics = np.stack([ordered[..., :k].mean(-1) for k in (1, 4, 36)], axis=-1)
    dro = metrics[:, 0] - metrics[:, 1]
    ce = metrics[:, 2] - metrics[:, 3]
    return 100 * np.stack([dro, ce, dro - ce], axis=-1)


def run(source):
    m = pd.read_csv(HERE / 'evidence/b2_manifest_rebuilt.csv').set_index('img_id', verify_integrity=True)
    m['object'] = m.img_path.str.split('/').str[1]
    test = m.query("split_name == 'test'").reset_index().sort_values(['group_id', 'img_id'])
    train = m.query("split_name == 'train'").sort_index()
    assert len(train) == 5400 and len(test) == 1800 and (test.groupby('group_id').size() == 50).all()
    data, weights = [], {}
    for loss, name in enumerate(('P0_ABC_FastDRO', 'P1_CE')):
        with ZipFile(source / f'NICO_B2_{name}_results.zip') as archive:
            for arm in ('A', 'B'):
                for seed in SEEDS:
                    path = f'runs/{arm}_s{seed}/'
                    pred = pd.read_csv(archive.open(path + 'test_predictions.csv')).sort_values(['group_id', 'img_id'])
                    for key in ['img_id', 'group_id', 'y']:
                        np.testing.assert_array_equal(pred['y_true' if key == 'y' else key], test[key])
                    np.testing.assert_array_equal(pred.correct, pred.y_pred == pred.y_true)
                    data.append(pred.correct.to_numpy(dtype=float).reshape(36, 50))
                    p = pd.read_csv(archive.open(path + 'sampling_probabilities.csv'),
                                    float_precision='round_trip').set_index('img_id').sort_index()
                    np.testing.assert_array_equal(p.index, train.index)
                    np.testing.assert_array_equal(p.group_id, train.group_id)
                    np.testing.assert_allclose(p.p.sum(), 1)
                    if loss == 0:
                        weights[arm, seed] = p.p
                    else:
                        np.testing.assert_allclose(weights[arm, seed], p.p, rtol=1e-10, atol=1e-14)
    tv = []
    for seed in SEEDS:
        d = weights['A', seed] - weights['B', seed]
        np.testing.assert_allclose(d.groupby(train.group_id).sum(), 0, atol=1e-12)
        tv.append(50 * d.groupby([train.group_id, train.object]).sum().abs().sum())
    print('Object-by-group mass TV (pp)', np.round(tv, 3), 'mean', np.mean(tv))
    data = np.array(data).reshape(4, 5, 36, 50)
    point = contrasts(data.mean(-1)[None]).mean(axis=1)[0]
    rng = np.random.default_rng(7345)
    reps = []
    for _ in range(100):
        # The same resampled test images serve all 20 runs, nested in fixed groups.
        w = rng.multinomial(50, [0.02] * 50, size=(100, 36)) / 50
        v = contrasts(np.einsum('asiq,biq->basi', data, w, optimize=True))
        # Each sampled seed carries all four conditions together.
        reps.append(v[np.arange(100)[:, None], rng.integers(0, 5, (100, 5))].mean(axis=1))
    lo, hi = np.percentile(np.concatenate(reps), [2.5, 97.5], axis=0)
    rows = []
    for i, metric in enumerate(('WGA', 'Worst-4', 'Overall')):
        for j, contrast in enumerate(('Fast-DRO A-B', 'CE A-B', 'Fast-DRO minus CE interaction')):
            rows.append((metric, contrast, point[i, j], lo[i, j], hi[i, j]))
    out = pd.DataFrame(rows, columns=['metric', 'contrast', 'estimate_pp', 'bootstrap_p025_pp', 'bootstrap_p975_pp'])
    print(out.round(3).to_string(index=False))
    out.to_csv(HERE / 'evidence/b2_posthoc_sensitivity.csv', index=False, float_format='%.4f')


if __name__ == '__main__':
    run(Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parents[1])
