"""Check C0 recommendations at later observed hits and on a finer hard grid."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from run import (FROZEN_DATASETS, PERCENTILES, REFIT, REPO, ROOT, RUNTIME, SEED, action_values,
                 actor_event_index, add_scores, as_stationary, baseline_events, build_environments,
                 condition_markov, fit_baseline, hard_first_actions, hash_file, heldout_environment,
                 load_ledger, report_pairs, select, source_files, summary_table)


def run_late(out, intervals):
    records, comparisons = [], []
    inputs = {Path(__file__), Path(__file__).with_name('run.py'), REFIT / 'coefficients.csv',
              REFIT / 'config.json', RUNTIME / 'outputs/fatigue_terminal/baseline_train.npz'}
    test_events = baseline_events(pd.read_csv(REPO / '01_data_16zone/results/splits/test.csv'), 'test')
    counts = np.zeros((4096, 144), dtype=int)
    np.add.at(counts, (test_events.state_i.to_numpy(int), actor_event_index(test_events)), 1)
    support = counts.reshape(4096, 8, 18)[..., :16].reshape(4096, 128)
    for model in FROZEN_DATASETS:
        system, _, env, parts = build_environments(RUNTIME, model)
        baseline = system.transition.baseline
        heldout = condition_markov(fit_baseline(test_events, baseline.order, baseline.alphas,
                                               baseline.tau, fit_scope='test').probability)
        kernel = env['C0']
        train, test = as_stationary(kernel), as_stationary(heldout_environment(kernel, parts, heldout))
        ledger = load_ledger(RUNTIME, model, kernel.costs)
        inputs.update(source_files(REPO, model).values())
        frame = ledger.events.loc[ledger.events.split.eq('test')].copy().reset_index(drop=True)
        frame['own'] = np.where(frame.parity.eq(1), frame.state_D_A, frame.state_D_B)
        frame['other'] = np.where(frame.parity.eq(1), frame.state_D_B, frame.state_D_A)
        budgets = {p: b for p, b in zip((25, 50, 75, 90), ledger.budgets) if p in PERCENTILES}
        natural_map = select(kernel, np.arange(4096), action_values(train, train.win))
        natural = pd.Series(natural_map[frame.state_i], index=frame.index)
        scores = {m: action_values(test, reward, natural_map) for m, reward in
                  [('win', test.win), ('own_cost', test.a), ('other_cost', test.b)]}
        hard = hard_first_actions(kernel, frame, budgets, intervals, lambda data: print(model, data, flush=True))
        comparison = hard_first_actions(kernel, frame, budgets, 32, lambda data: None)
        for cohort, subset in [('fourth', frame.loc[frame.stroke_no.eq(4)]),
                               ('later', frame.loc[frame.stroke_no.gt(4)])]:
            columns = ['match_id', 'set_id', 'rally_id', 'stroke_no', 'state_i', 'own', 'other']
            parts = report_pairs(subset[columns], hard, natural, f'test_Q_{cohort}', model, 'C0', budgets, support)
            for table in parts:
                add_scores(table, scores)
                p = int(table.percentile.iloc[0])
                fine, coarse = table.hard_action.to_numpy(), comparison[p].loc[table.index].to_numpy()
                evaluated = scores['win'][table.state_i.to_numpy(int)]
                ix = np.arange(len(table))
                comparisons.append(dict(model=model, cohort=cohort, percentile=p, entries=len(table),
                                        action_changed=(fine != coarse).mean(),
                                        mean_fine_minus_coarse_win=(evaluated[ix, fine]-evaluated[ix, coarse]).mean()))
                table['hard_action_grid32'] = coarse
                records.append(table)
    table = pd.concat(records, ignore_index=True)
    table.to_parquet(out / 'later_actions.parquet', index=False)
    summary_table(table).to_csv(out / 'later_summary.csv', index=False)
    pd.DataFrame(comparisons).to_csv(out / 'hard_grid_check.csv', index=False)
    (out / 'RUN.json').write_text(json.dumps(dict(status='completed', run_id=out.name, seed=SEED,
          grid=intervals, inputs={str(p.relative_to(ROOT)): hash_file(p) for p in sorted(inputs)},
          outputs={p.name: hash_file(p) for p in sorted(out.iterdir())}), indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_id')
    parser.add_argument('--grid', type=int, default=64)
    args = parser.parse_args()
    if not args.run_id.replace('-', '').replace('_', '').isalnum() or args.grid <= 32:
        parser.error('Provide a unique run ID and a grid finer than 32')
    out = ROOT / '14_stamina_policy_integration/results/runs' / args.run_id
    out.mkdir(parents=True, exist_ok=False)
    run_late(out, args.grid)
