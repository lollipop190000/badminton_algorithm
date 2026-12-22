"""Pack the six original payoffs per trial and independently check both paired estimates."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

POLICIES = ['incoming', *(f'cql53_seed{i}' for i in range(42, 47))]
KEYS = ['condition', 'trial']
START = [*KEYS, 'opening_state', 'opening_incoming', 'opening_A', 'opening_B', 'path_seed']


def pack(source, dest):
    groups = []
    for condition in (10, 11):
        frame = None
        for policy in POLICIES:
            path = source / 'raw' / policy / f'condition_{condition:02}' / 'rallies.parquet'
            rallies = pd.read_parquet(path, columns=[*START, 'policy', 'payoff'])
            if not (rallies.policy.eq(policy) & rallies.condition.eq(condition)).all():
                raise ValueError(f'Unexpected trial labels in {path}')
            if frame is None:
                frame = rallies[START].copy()
            else:
                pd.testing.assert_frame_equal(frame[START], rallies[START])
            frame[policy] = rallies.payoff
        groups.append(frame[KEYS + POLICIES])
    pd.concat(groups, ignore_index=True).to_parquet(dest, compression='zstd', index=False)


def check(folder, model, estimates):
    path = folder / model
    trials = pd.read_parquet(path / 'paired_payoffs.parquet')
    expected = pd.MultiIndex.from_product([[10, 11], range(20000)], names=KEYS)
    if not trials.set_index(KEYS).index.equals(expected) or not trials[POLICIES].isin([0, .5, 1]).all().all():
        raise ValueError(f'Invalid trial keys or payoffs for {model}')
    conditions = pd.read_csv(path / 'conditions.csv').set_index(['condition', 'policy'])
    for metric, gap, interval in [('strict_win', 'strict_win_gap', 'paired_strict_mc95'),
                                  ('model_win_value', 'win_value_gap', 'paired_value_mc95')]:
        differences = []
        for condition, rows in trials.groupby('condition'):
            values = rows[POLICIES].to_numpy()
            if metric == 'strict_win':
                values = (values == 1).astype(float)
            np.testing.assert_allclose(values.mean(axis=0), conditions.loc[condition].loc[POLICIES, metric],
                                       atol=1e-12, rtol=0)
            differences.append(values[:, 0] - values[:, 1:].mean(axis=1))
        # Average seeds within a trial before estimating uncertainty across matched starts.
        mean = np.mean(differences)
        se = np.sqrt(sum(np.var(d, ddof=1) / len(d) for d in differences)) / 2
        np.testing.assert_allclose([mean, mean - 1.96 * se, mean + 1.96 * se],
                                   [estimates[gap], *estimates[interval]], atol=1e-12, rtol=0)
        print(f'{model} {metric}: {100*mean:.4f} pp, paired 95% MC [{100*(mean-1.96*se):.4f}, {100*(mean+1.96*se):.4f}]')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path, help='Published run or locally reproduced run')
    parser.add_argument('--pack-from', type=Path, help='Optional local run with the original raw logs')
    args = parser.parse_args()
    record = json.loads((args.folder / 'RUN.json').read_bytes())
    for name in ('M0_v2', 'M3_v2'):
        dest = args.folder / name / 'paired_payoffs.parquet'
        if args.pack_from is not None:
            if dest.exists():
                raise FileExistsError(dest)
            pack(args.pack_from / name, dest)
        check(args.folder, name, record['models'][name])
