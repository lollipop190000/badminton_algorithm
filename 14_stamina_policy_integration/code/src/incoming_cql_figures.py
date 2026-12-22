"""Paper-style comparisons of CQL and corrected Bellman on shared inputs."""
import argparse
from pathlib import Path

from matplotlib import pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

from src.research_paper_figures import BLUE, GRAY, INK, ORANGE, TEAL, grid, panel, save, set_style


LABELS=[('actual','Observed',INK),('cql53','CQL (53)',GRAY),('cql61','CQL (61)',ORANGE),
        ('baseline','Bellman',BLUE),('incoming_low','Incoming (low)','#a4cfc8'),
        ('incoming_middle','Incoming (mid)','#5eaaa0'),('incoming_high','Incoming (high)',TEAL)]


def render(run):
    set_style()
    labels=LABELS
    observed=pd.read_csv(run/'observed_metrics.csv')
    score=pd.read_csv(run/'simulation_comparison.csv')
    panels=[('Test match receipts',observed.loc[observed.metric.eq('counter_smash')],'rate',labels),
            ('Simulation, first recommendation',score,'first_counter_rate',labels[1:]),
            ('Simulation, all focal shots',score,'all_counter_rate',labels[1:]),
            ('Simulated original reward',score,'expected_reward',labels[1:])]
    fig,axes=plt.subplots(2,2,figsize=(7.05,5.8))
    fig.subplots_adjust(left=.22,bottom=.13,right=.96,top=.91,wspace=.45,hspace=.4)
    for ax,(title,frame,metric,options),letter in zip(axes.flat,panels,'abcd',strict=True):
        idx=frame.set_index(['model','policy'])[metric]
        pos=np.arange(len(options))[::-1]
        colors=[p[2] for p in options]
        for i,model in enumerate(['M0_v2','M3_v2']):
            vals=[idx.loc[model,k] for k,_,_ in options]
            yy=pos+(.18 if i==0 else -.18)
            ax.barh(yy,vals,height=.31,color=colors if i==0 else 'white',edgecolor=colors,linewidth=.8)
            for v,y,color in zip(vals,yy,colors,strict=True):
                if v==0:
                    ax.scatter(0,y,s=8,facecolor=color if i==0 else 'white',edgecolor=color,clip_on=False,zorder=6)
        panel(ax,letter,title)
        ax.set_yticks(pos,[p[1] for p in options],fontsize=8)
        ax.yaxis.set_tick_params(length=0)
        ax.set_xlim(0,1)
        ax.set_xticks(np.linspace(0,1,5))
        ax.xaxis.set_major_formatter(PercentFormatter(1,decimals=0))
        grid(ax,'x')
    fig.legend(handles=[Patch(facecolor=BLUE,edgecolor=BLUE,label='M0'),Patch(facecolor='white',edgecolor=BLUE,label='M3')],
               ncol=2,loc='lower center',bbox_to_anchor=(.5,.025))
    save(fig,run,'cql_incoming_comparison')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('results',type=Path)
    render(p.parse_args().results)
