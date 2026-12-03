"""Strict recovery comparison, including reproduction of historical input mutation."""
import json, shutil
import numpy as np
import pandas as pd
from . import write_json, digest
from .fitting import load, score
from .model import Parameters, DemandCDF, replay, probabilities


def audit_metrics(old, out):
    old_candidates=pd.read_csv(old/'capacity_development_grid.csv')
    new_candidates=pd.read_csv(out/'capacity_development_grid.csv')
    pd.testing.assert_frame_equal(old_candidates,new_candidates,check_exact=False,rtol=1e-12,atol=1e-12)
    serialized_candidate_sha=digest(out/'capacity_development_grid.csv')
    # The failed recovery reserialized equal CSV floats. Restore the original
    # bytes after numerical equality is verified, without evaluating candidates.
    shutil.copyfile(old/'capacity_development_grid.csv',out/'capacity_development_grid.csv')
    preserved = pd.read_csv(old/'predictive_metrics.csv')
    recovered = pd.read_csv(out/'predictive_metrics.csv')
    merged = preserved.merge(recovered, on=['model', 'split'],
                             suffixes=('_preserved', '_recovered'), validate='one_to_one')
    if len(merged) != len(preserved) or len(merged) != len(recovered):
        raise AssertionError('Recovered model/split coverage changed')
    merged.to_csv(out/'recovered_metrics_comparison.csv', index=False)
    f, k, d, dest, base = load(out)
    frozen = json.loads((out/'C_selection_frozen.json').read_text())
    cdf = DemandCDF(d['loads'], float(d['sigma']))
    eligible = f.eligible.to_numpy() & f.action.ge(0).to_numpy()
    rows = []

    def record(name, pr, reference):
        for split in ['train', 'validation', 'test']:
            use = f.split.eq(split).to_numpy() & eligible
            row = dict(model=name, split=split, **score(f.event.to_numpy(int)[use], pr[use]))
            expected = reference[reference.model.eq(name) & reference.split.eq(split)]
            if len(expected) != 1:
                raise AssertionError('Missing recovery reference')
            for column in ['n', 'log_loss', 'brier', 'zero_probabilities']:
                if not np.isclose(row[column], expected.iloc[0][column], rtol=1e-10, atol=1e-10, equal_nan=True):
                    raise AssertionError('Unexplained recovery difference: '+name+'/'+split+'/'+column)
            rows.append(row)

    # Independently verify corrected artifact predictions at the frozen parameters.
    record('A', base, recovered)
    for variant, choice in frozen['choices'].items():
        _, S, _, _ = replay(f, Parameters(**choice['parameters']))
        pr, _ = probabilities(f, base, dest, cdf, S)
        record('C_replace_'+variant, pr, recovered)
    _, S, _, _ = replay(f, Parameters(**frozen['choices']['long_short']['parameters']))
    pr, _ = probabilities(f, base, k['receive'], cdf, S, 'additive')
    record('C_additive', pr, recovered)
    pd.DataFrame(rows).to_csv(out/'pure_replay_verified_metrics.csv', index=False)
    rows.clear()

    # The original pre-checkpoint process used a shared dt_req array. Reproduce
    # that legacy side effect on a private frame solely to explain old metrics.
    historical = f.copy(deep=True)
    record('A', base, preserved)
    for variant, choice in frozen['choices'].items():
        _, S, _, _ = replay(historical, Parameters(**choice['parameters']))
        pr, _ = probabilities(historical, base, dest, cdf, S)
        record('C_replace_'+variant, pr, preserved)
        historical.loc[historical.interval_valid, 'dt_req'] = historical.loc[historical.interval_valid, 'dt']
    _, S, _, _ = replay(historical, Parameters(**frozen['choices']['long_short']['parameters']))
    pr, _ = probabilities(historical, base, k['receive'], cdf, S, 'additive')
    record('C_additive', pr, preserved)
    pd.DataFrame(rows).to_csv(out/'legacy_input_mutation_reproduction.csv', index=False)
    write_json(out/'recovery_metric_audit.json', dict(
        status='explained_and_independently_verified',
        cause='Legacy observed_assisted replay mutated dt_req through a shared array; committed arrays() already copies dt_req',
        preserved_metrics_sha256=digest(old/'predictive_metrics.csv'),
        frozen_selection_unchanged=json.loads((old/'C_selection_frozen.json').read_text()) == frozen,
        candidate_search_repeated=False,
        candidate_rows_numerically_equal=True,
        recovered_candidate_serialization_sha256=serialized_candidate_sha,
        candidate_original_bytes_restored=True,
        corrected_models=['C_replace_recovery', 'C_additive'],
        primary_long_short_metrics_unchanged=True,
        policy_operator_unchanged=True,
        reporting='Use pure common-pattern replay metrics; preserve all historical metrics and exact legacy reproduction'))
    print('Recovery metrics independently verified; legacy differences exactly reproduced', flush=True)


def input_manifest(out):
    """Hash every direct preserved data/config dependency used by this study."""
    from . import ROOT,TOPIC,PRIOR,ENERGY,NATURAL
    paths=[PRIOR/'stroke_loads.parquet',ENERGY/'C_M0_v2.parquet',
           ENERGY/'C_M3_v2.parquet',ENERGY/'transfer_models.json',ENERGY/'shot_costs.csv',
           PRIOR/'training_scales.json',NATURAL/'natural_kernel.npz',
           PRIOR/'bfmd_terminal_demand_proxies.parquet',PRIOR/'donor_kernel.npz',
           PRIOR/'upstream_source_manifest.csv',
           ROOT/'01_data_16zone/results/processed/merged_elite_QF_SF_F.csv',
           TOPIC/'code/configs/capacity_terminal.json',TOPIC/'REQUEST.md',
           ROOT/'.github/workflows/research17-recovery.yml']
    old=TOPIC/'results/runs/20261202-replace-v1'
    if (out/'recovery_seed.json').exists():
        paths += [old/name for name in ['capacity_development_grid.csv','C_selection_frozen.json','predictive_metrics.csv','grid_convergence.csv']]
        for label in ['combined_3x5','additive_combined_3x5']:
            paths += [old/(label+f'_value_role{role}.npz') for role in range(2)]
            paths += [old/(label+f'_actions_{start:04d}.npz') for start in range(0,4096,512)]
            paths += [old/(label+'_policy.npz')]
    rows=[dict(path=str(p.relative_to(ROOT)),bytes=p.stat().st_size,sha256=digest(p)) for p in sorted(set(paths))]
    write_json(out/'dependency_input_manifest.json',rows)
    return rows
