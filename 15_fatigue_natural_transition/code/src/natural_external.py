"""Reproduce independently published laboratory summaries, with explicit data-quality audit."""
import argparse
import hashlib
import json
from pathlib import Path
import urllib.request
import numpy as np
import pandas as pd
from scipy.stats import ttest_rel,t

SOURCES={
    's001.xlsx':'https://journals.plos.org/plosone/article/file?id=10.1371/journal.pone.0337467.s001&type=supplementary',
    's002.xlsx':'https://journals.plos.org/plosone/article/file?id=10.1371/journal.pone.0337467.s002&type=supplementary',
}


def audit_laboratory(cache,out):
    out.mkdir(parents=True,exist_ok=True)
    if (out/'laboratory_audit.json').exists():raise FileExistsError('External audit already exists')
    records=[]
    for name,url in SOURCES.items():
        path=cache/name
        if not path.exists():
            cache.mkdir(parents=True,exist_ok=True)
            with urllib.request.urlopen(url,timeout=60) as response:path.write_bytes(response.read())
        records.append(dict(url=url,filename=name,bytes=path.stat().st_size,sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    performance=pd.read_excel(cache/'s002.xlsx',sheet_name='Portrait')
    fatigue=pd.read_excel(cache/'s001.xlsx')
    summary=performance.groupby('time (min)')[['speed','accuracy']].agg(['mean','std','count'])
    summary.columns=['_'.join(x) for x in summary.columns]
    summary.reset_index().to_csv(out/'laboratory_recomputed_summary.csv',index=False)
    paper_speed=[198.21,190.71,184.58,177.21];paper_accuracy=[16.92,12.48,11.32,9.12]
    comparison=pd.DataFrame(dict(minutes=[0,20,40,60],paper_speed=paper_speed,paper_accuracy=paper_accuracy,
             file_speed=summary.speed_mean.to_numpy(),file_accuracy=summary.accuracy_mean.to_numpy(),file_n=summary.speed_count.to_numpy()))
    comparison['speed_discrepancy']=comparison.file_speed-comparison.paper_speed
    comparison.to_csv(out/'laboratory_paper_discrepancies.csv',index=False)
    paired=[]
    for metric in ['speed','accuracy']:
        wide=performance.pivot(index='number',columns='time (min)',values=metric)
        for minutes in [20,40,60]:
            d=(wide[minutes]-wide[0]).dropna();n=len(d);se=float(d.std(ddof=1)/np.sqrt(n))
            delta=float(d.mean());margin=float(t.ppf(.975,n-1)*se)
            paired.append(dict(metric=metric,minutes=minutes,n=n,mean_change=delta,low95=delta-margin,high95=delta+margin,
                               p_value=float(ttest_rel(wide[minutes],wide[0]).pvalue),
                               interpretation='Exploratory source-file audit; inconsistent sample description; not a match fatigue coefficient'))
    pd.DataFrame(paired).to_csv(out/'laboratory_paired_changes.csv',index=False)
    result=dict(paper_n=24,source_performance_subjects=int(performance.number.nunique()),source_performance_rows=len(performance),
                source_fatigue_subjects=int(fatigue.number.nunique()),source_ids=sorted(performance.number.unique().tolist()),
                source_performance_times=sorted(performance['time (min)'].unique().tolist()),
                duplicated_subject_time=bool(performance.duplicated(['number','time (min)']).any()),
                sources=records,parameter_calibration='BLOCKED',
                reasons=['Article reports n=24, supplementary performance file contains 25 subject IDs; no participant removed to force agreement',
                         'Reported speed means do not exactly match the provided source file; accuracy means do',
                         'Article text says Borg RPE 6-20, but Table2 and supplemental scores use 0-like values',
                         'Accuracy is a target scoring total, not landing covariance; cannot map score reduction to SD inflation',
                         'Mixed physical/mental intervention cannot isolate purely physical fatigue',
                         'Independent laboratory mechanism data do not validate full-match W/L/Q or strategy effects'])
    (out/'laboratory_audit.json').write_text(json.dumps(result,indent=2)+'\n')
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--cache',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    args=p.parse_args();print(json.dumps(audit_laboratory(args.cache,args.out),indent=2))
