"""Export matched recommendations and the manuscript figure from a completed M0 run."""
from pathlib import Path

import numpy as np
import pandas as pd

from src.estimate_markov_q import ORDER_COLUMNS


def export_decisions(run):
    keys = [*ORDER_COLUMNS, 'p_focal', 'p_other']
    inputs = sorted((run/'logged').glob('*.parquet'))
    if len(inputs) != 48:
        raise ValueError('Expected 16 prediction tables for each of three policies')
    long = pd.concat([pd.read_parquet(path) for path in inputs], ignore_index=True)
    covariates = ['split','state_i','parity','own_remaining','other_remaining','incoming','actual','receive_zone']
    merged = long.pivot(index=keys + covariates, columns='policy', values='action')
    if merged.isna().any().any() or len(merged)*3 != len(long):
        raise ValueError('Logged policies did not evaluate identical strokes and budgets')
    merged = merged.add_suffix('_action').reset_index()
    if merged.duplicated(keys).any():
        raise ValueError('Covariates differ across policies')
    merged.to_parquet(run/'logged_predictions.parquet', index=False, compression='zstd')


def figure(run):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    rates = pd.read_csv(run/'logged_accuracy_and_responses.csv')
    rates = rates.loc[(rates.split == 'test') & (rates.cohort == 'p50_p50')]
    rollout = pd.read_csv(run/'rollout_summary.csv').set_index('policy')
    names = ['baseline', 'zone', 'incoming']
    labels = ['Bellman', 'Receiving zone', 'Zone + incoming shot']
    colors = ['#545e67', '#4077a2', '#008269']
    fig, axes = plt.subplots(1, 3, figsize=(10.4, 3.15), constrained_layout=True)
    for ax, response, title in zip(axes[:2], ['match','smash'], ['Observed shot agreement','Smash after smash']):
        rows = rates[rates.response.eq(response)].set_index('policy').loc[names]
        values = 100 * rows.rate.to_numpy()
        low, high = 100*rows.low.to_numpy(), 100*rows.high.to_numpy()
        for j, v in enumerate(values):
            ax.errorbar(v,j,xerr=[[max(0,v-low[j])],[max(0,high[j]-v)]],fmt='o',color=colors[j],capsize=4)
            ax.annotate(f'{v:.1f}%', (v,j), xytext=(0,10), textcoords='offset points',ha='center',fontsize=9)
        ax.set_title(title,fontsize=11)
        ax.set_xlim(-1, max(high)*1.13+1)
        ax.set_xlabel('Test strokes (%)')
    for j, name in enumerate(names):
        a = 100*rollout.loc[name,'payoff']
        b = 100*rollout.loc[name,'opponent_exhaustion']
        axes[2].scatter([a,b],[j,j],marker='o',s=35,facecolors=[colors[j],'white'],edgecolors=colors[j])
        for value in [a,b]:
            axes[2].annotate(f'{value:.1f}',(value,j),xytext=(0,10),textcoords='offset points',ha='center',fontsize=9)
    axes[2].set_title('Simulated rallies',fontsize=11)
    axes[2].set_xlabel('Open: opponent exhaustion (%)\nFilled: mean reward × 100')
    axes[2].set_xlim(0,100)
    for i, ax in enumerate(axes):
        ax.set_yticks([0,1,2],labels if i==0 else [])
        ax.set_ylim(2.55,-.6)
        ax.grid(axis='x',alpha=.18)
        ax.spines[['right','top']].set_visible(False)
    fig.savefig(run/'m0_response_comparison.png', dpi=180)
    plt.close(fig)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path)
    args = parser.parse_args()
    export_decisions(args.run)
    figure(args.run)

