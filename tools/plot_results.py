"""Plot training progress or paired-controller robustness CSV files."""
import argparse,csv
from pathlib import Path
import numpy as np

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--csv',required=True);p.add_argument('--out',required=True);a=p.parse_args()
    import matplotlib.pyplot as plt
    with Path(a.csv).open(encoding='utf-8-sig') as f:rows=list(csv.DictReader(f))
    if not rows:raise ValueError('no rows')
    fig,ax=plt.subplots(figsize=(9,5))
    if 'steps' in rows[0]:
        for key,label in [('lift_rate','Lift'),('transfer_rate','Transfer'),('physical_success_rate','Physical success')]:ax.plot([int(r['steps']) for r in rows],[100*float(r[key]) for r in rows],marker='o',label=label)
        ax.set_xlabel('SAC environment steps (excluding prefill)')
    elif 'controller' in rows[0]:
        profiles=list(dict.fromkeys(r['profile'] for r in rows));x=np.arange(len(profiles));w=.34
        for i,c in enumerate(('dls','qp')):
            vals={r['profile']:100*float(r['physical_success_rate']) for r in rows if r['controller']==c};ax.bar(x+(i-.5)*w,[vals.get(k,np.nan) for k in profiles],w,label=c.upper())
        ax.set_xticks(x,profiles,rotation=25,ha='right')
    else:raise ValueError('expected evaluation.csv or controller summary.csv')
    ax.set_ylim(0,105);ax.set_ylabel('Success rate (%)');ax.legend();ax.grid(axis='y',alpha=.2);fig.tight_layout();fig.savefig(a.out,dpi=160);plt.close(fig)
if __name__=='__main__':main()
