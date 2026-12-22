"""Audit original payoff, all responses and per-rally penalties without re-solving."""
import hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
SRC = ROOT.parent/'m0-high-pr41-source'
def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

run = dict(run_id=ROOT.name,opponent='Axelsen 3 zones (#30)',penalty='HIGH incoming (#40), Bellman only',
           comparison='frozen CQL 53, seeds 42 through 46',environment='C',models={})
summaries, response_tables, diagnostics = [], [], []
for model in ['M0_v2','M3_v2']:
    d = ROOT/model
    grid = json.loads((d/'grid.json').read_bytes())
    paired = json.loads((d/'paired.json').read_bytes())
    cols = pd.read_csv(d/'conditions.csv')
    assert len(cols)==12 and set(cols.condition)=={10,11} and set(cols.samples)=={20000}
    assert paired['grid_sha256']==grid['raw_sha256'] and paired['opponent_sha256']==grid['profile_sha256']
    assert paired['opponent_draws_verified'] and paired['unique_matched_starts']==40000
    assert grid['shape']==[71,71,9*4096,1] and grid['strength']=='high'
    assert (cols.qa==50).all() and (cols.qb==50).all()
    delta = cols.simulation_minus_grid_penalized.dropna().abs()
    assert len(delta)==2
    diff = []
    for cond, group in cols.groupby('condition'):
        wins = {}
        assert len(group.policy.unique())==6
        for row in group.itertuples():
            p = d/'raw'/row.policy/f'condition_{cond:02}'
            r = pd.read_parquet(p/'rallies.parquet')
            h = pd.read_parquet(p/'hits.parquet', columns=['controlled','previous_shot','selected_shot','penalty','trial','reason'])
            assert len(r)==20000 and len(h)==row.hits and r.trial.tolist()==list(range(20000))
            np.testing.assert_array_equal(h.groupby('trial').size(),r.simulated_strokes)
            np.testing.assert_array_equal(h.groupby('trial').reason.last(),r.reason)
            success = ['natural_win_A','exhaust_B'] if row.focal=='A' else ['natural_loss_A','exhaust_A']
            w = r.reason.isin(success).to_numpy()
            np.testing.assert_array_equal(r.payoff,w+0.5*r.reason.eq('exhaust_both').to_numpy())
            np.testing.assert_allclose([w.mean(),r.payoff.mean()],[row.strict_win,row.model_win_value])
            np.testing.assert_allclose(r.payoff-r.penalty_total,r.payoff_minus_penalty)
            if row.policy=='incoming':
                # solve.py uses case order A then B (conditions 11 then 10).
                role = 11-int(cond)
                coarse,fine = [a['query_values'][role] for a in grid['attempts']]
                np.testing.assert_allclose(row.grid_expected_penalized,fine[0])
                states,counts = np.unique(r.opening_state,return_counts=True)
                points = [('mean',None,None)]
                for state in states[np.argsort(-counts,kind='stable')[:3]]:
                    block = r[r.opening_state.eq(state)]
                    a,b = block.total_A-block.opening_A,block.total_B-block.opening_B
                    trial = ((a-a.median())**2+(b-b.median())**2).idxmin()
                    zones = (state//256+1,state//16%16+1,state%16+1)
                    points.append(('-'.join(map(str,zones)),trial,r.opening_incoming.iloc[trial]))
                for (point,trial,shot),lo,hi in zip(points,coarse,fine,strict=True):
                    diagnostics.append(dict(model=model,focal=row.focal,condition=cond,zones=point,
                        trial=trial,incoming=shot,grid35=lo,grid70=hi,abs_change=abs(hi-lo)))
            wins[row.policy] = w.astype(float)
            h['charged'] = h.penalty.gt(0)
            table = h.groupby(['controlled','previous_shot','selected_shot']).agg(count=('trial','size'),
                charged=('charged','sum'),total_penalty=('penalty','sum')).reset_index()
            response_tables.append(table.assign(model=model,strategy='Bellman HIGH' if row.policy=='incoming' else 'CQL 53'))
        diff.append(wins.pop('incoming')-np.mean(list(wins.values()),axis=0))
    gap = float(np.mean(diff))
    se = np.sqrt(sum(v.var(ddof=1)/len(v) for v in diff))/len(diff)
    df = pd.read_csv(d/'summary.csv')
    np.testing.assert_allclose(df.strict_win.iloc[0]-df.strict_win.iloc[1],gap)
    np.testing.assert_allclose(df.win_value.iloc[0]-df.win_value.iloc[1],paired['win_value_difference'])
    summaries.append(df.assign(model=model))
    run['models'][model] = dict(strict_win_gap=gap,paired_strict_mc95=[gap-1.96*se,gap+1.96*se],
        win_value_gap=paired['win_value_difference'],paired_value_mc95=paired['mc_ci_95'],
        refinement_max=grid['attempts'][-1]['max_query_change'],max_abs_mc_minus_grid=float(delta.max()),
        refinement_pass=grid['refinement_within_0_02'],mc_pass=bool(delta.max()<=.02),
        grid_residual=grid['attempts'][-1]['sampled_residual'],rallies=int(df.rallies.sum()),hits=int(df.hits.sum()))
    print(model, run['models'][model], flush=True)
df = pd.concat(summaries)
pd.DataFrame(diagnostics).to_csv(ROOT/'refinement.csv',index=False)
df.to_csv(ROOT/'summary.csv',index=False)
keys = ['model','strategy','controlled','previous_shot']
t = pd.concat(response_tables).groupby(keys+['selected_shot'])[['count','charged','total_penalty']].sum().reset_index()
t['response_fraction']=t['count']/t.groupby(keys)['count'].transform('sum')
t.to_csv(ROOT/'responses.csv',index=False)
run['runtime'] = {str(p.relative_to(SRC)):sha(p) for p in (SRC/'.runtime').glob('src/*.py')}
run['runtime']['.runtime/scripts/solve_high_pr41_p50.py']=sha(SRC/'.runtime/scripts/solve_high_pr41_p50.py')
run['files'] = {p.relative_to(ROOT).as_posix():sha(p) for p in sorted(ROOT.rglob('*'))
                if p.suffix in {'.csv','.json','.parquet','.py'} and p.name!='RUN.json'}
run['status']='completed'
(ROOT/'RUN.json').write_text(json.dumps(run,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8')
print(df.to_string(index=False))
