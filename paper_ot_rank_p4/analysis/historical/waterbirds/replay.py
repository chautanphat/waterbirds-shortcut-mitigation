from pathlib import Path
import os
import sys
import subprocess

root = Path(__file__).resolve().parent
work = root / 'recomputed'
work.mkdir(exist_ok=True)
env = dict(os.environ, P2_WORK=str(work), P2_INPUT=str(root / 'input'))
subprocess.run([sys.executable, str(root / 'protocol/worker.py'), 'merge', '1'], env=env, check=True)
import pandas as pd
for name in ('metrics_per_seed','contrasts','bootstrap_summary','checkpoint_audit','group_metrics','test_order'):
    expected = pd.read_csv(root / 'results' / (name + '.csv'))
    actual = pd.read_csv(work / 'WB_P2_joint' / (name + '.csv'))
    pd.testing.assert_frame_equal(expected, actual, check_exact=False, atol=1e-8, rtol=1e-8)
print(expected.shape, 'All six summaries match')
metrics = pd.read_csv(work / 'WB_P2_joint/metrics_per_seed.csv')
print(metrics.query("stage=='best'").groupby(['loss','arm']).wga.mean())
