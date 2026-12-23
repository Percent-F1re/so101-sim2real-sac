"""Generate README figures from the original paired RGB result ZIP (no simulator)."""
import argparse, json, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import binomtest, wilcoxon

DLS, QP = '#526580', '#087F8C'

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--results',required=True);p.add_argument('--out',default='assets/figures')
    a=p.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(a.results) as z:
        assert z.testzip() is None
        def read(name):
            matches=[s for s in z.namelist() if s.split('/')[-1]==name]
            if len(matches)!=1:raise ValueError(f'Expected one {name}')
            return z.open(matches[0])
        config=json.load(read('config.json'));audit=json.load(read('pair_audit.json'))
        d,q=[pd.read_csv(read(c+'_nominal_episodes.csv')).set_index('seed').sort_index() for c in ('dls','qp')]
        diag=pd.read_json(read('qp_nominal_controller_episodes.jsonl'),lines=True)
    assert audit['paired_fields_match'] and audit['initial_observations_complete']
    assert d.index.is_unique and q.index.is_unique and d.index.equals(q.index) and d.direction.equals(q.direction)
    assert len(d)==100 and list(d.index)==list(range(62000,62100)) and config['args']['protocol']=='legacy-rgb'
    assert config['args']['observation']=='rgb' and config['args']['profiles']==['nominal']
    n=len(d);mask=d.safe_full_return_success & q.safe_full_return_success
    assert mask.any();dt=.04; cols=['steps','retreat_steps','return_steps']; td=d.loc[mask,cols].sum(axis=1)*dt;tq=q.loc[mask,cols].sum(axis=1)*dt
    nd=int((d.unified_success & ~q.unified_success).sum());nq=int((~d.unified_success & q.unified_success).sum())
    mp=binomtest(nq,nd+nq).pvalue if nd+nq else 1.
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False,'axes.labelcolor':'#28374B','xtick.color':'#28374B','ytick.color':'#28374B','text.color':'#172638','axes.titleweight':'bold','axes.edgecolor':'#CBD5E1','svg.fonttype':'none','figure.facecolor':'white','axes.facecolor':'white'})
    def save(fig,name):
        for ext in ('png','svg'):fig.savefig(out/f'{name}.{ext}',dpi=180,bbox_inches='tight',pad_inches=.22,facecolor='white')
        plt.close(fig)
    def title(fig,t,sub):
        fig.suptitle(t,x=.07,y=.99,ha='left',fontsize=19,fontweight='bold');fig.text(.07,.925,sub,fontsize=10,color='#526580')
    def grid(ax):ax.grid(axis='y',color='#E3E8EF',linewidth=.7);ax.set_axisbelow(True)
    # Figure 1: task completion and timing.
    fig,axs=plt.subplots(1,2,figsize=(12.4,5.2));fig.subplots_adjust(left=.08,right=.98,bottom=.20,top=.78,wspace=.32)
    title(fig,'Frozen SAC · RGB pick-and-place','SO-ARM 101 Native V2.5 | 100 paired seeds (62000–62099) | DLS vs LeRobot + PlaCo QP-IK')
    ax=axs[0];xx=np.arange(3);w=.34
    subsets=[np.ones(n,bool),d.direction==1,d.direction==-1];labels=['Overall','+Y','−Y']
    for j,(df,c,label) in enumerate(((d,DLS,'DLS'),(q,QP,'QP-IK'))):
        v=[100*df.loc[s,'unified_success'].mean() for s in subsets];bars=ax.bar(xx+(j-.5)*w,v,w,label=label,color=c)
        ax.bar_label(bars,labels=[f'{x:.0f}%' for x in v],padding=4,fontsize=10)
    ax.set(xticks=xx,xticklabels=labels,ylim=(0,114),yticks=[0,25,50,75,100],ylabel='Unified success (%)',title='A   Task success');grid(ax);fig.legend(*ax.get_legend_handles_labels(),loc='upper right',bbox_to_anchor=(.97,.90),ncol=2,frameon=False)
    ax=axs[1];x=np.arange(4);dd=list(d.loc[mask,cols].mean()*dt)+[td.mean()];qq=list(q.loc[mask,cols].mean()*dt)+[tq.mean()]
    for j,(v,c,label) in enumerate(((dd,DLS,'DLS'),(qq,QP,'QP-IK'))):
        b=ax.bar(x+(j-.5)*w,v,w,color=c,label=label);ax.bar_label(b,labels=[f'{v0:.2f}' for v0 in v],padding=3,fontsize=9)
    ax.set(xticks=x,xticklabels=['Pick &\nplace','Retreat','Return\nhome','Full task'],ylim=(0,12.3),ylabel='Simulation time (s)',title='B   Motion efficiency');grid(ax)
    fig.text(.08,.075,f'Exact paired McNemar p = {mp:.2f}; success-rate difference is not statistically significant.',fontsize=9,color='#526580');fig.text(.08,.035,f'Timing: {mask.sum()} pairs with safe full return for both controllers; QP faster in {(tq<td).sum()}/{len(td)} pairs. Not wall-clock time.',fontsize=9,color='#526580');save(fig,'rgb_main100_overview')
    # Figure 2: paired timing, direction colors and endpoint error.
    fig,axs=plt.subplots(1,2,figsize=(12.4,5.4));fig.subplots_adjust(left=.08,right=.97,bottom=.20,top=.78,wspace=.32)
    title(fig,'Paired task performance','Each point represents the same initial condition for both controllers (97 common safe-return successes).')
    for ax,x,y,label,t in [(axs[0],td,tq,'Full task simulation time (s)','A   Complete motion duration'),(axs[1],d.loc[mask,'xy_error_mm'],q.loc[mask,'xy_error_mm'],'Final cube XY error (mm)','B   Final placement error')]:
        lo=min(x.min(),y.min());hi=max(x.max(),y.max());pad=(hi-lo)*.09;lo=max(0,lo-pad);hi+=pad
        ax.plot([lo,hi],[lo,hi],'--',color='#8996A6',linewidth=1,label='Equal performance')
        for sign,c,m in [(1,'#526580','o'),(-1,'#B36C2E','^')]:
            s=d.loc[mask,'direction']==sign;ax.scatter(x[s],y[s],s=33,alpha=.75,c=c,marker=m,label=f'{"+" if sign==1 else "−"}Y',edgecolors='white',linewidths=.35)
        ax.set(xlim=(lo,hi),ylim=(lo,hi),xlabel='DLS · '+label,ylabel='QP-IK · '+label,title=t);ax.set_aspect('equal',adjustable='box');ax.grid(color='#E3E8EF',linewidth=.65);ax.set_axisbelow(True)
    axs[0].legend(loc='upper left',frameon=False,fontsize=9);fig.text(.08,.075,f'Full motion time: {td.mean():.3f} s → {tq.mean():.3f} s (−{100*(1-tq.mean()/td.mean()):.2f}%).',fontsize=10,color='#526580');fig.text(.08,.035,f'Placement error on matched successes: {d.loc[mask,"xy_error_mm"].mean():.3f} vs {q.loc[mask,"xy_error_mm"].mean():.3f} mm; Wilcoxon p = {wilcoxon(d.loc[mask,"xy_error_mm"],q.loc[mask,"xy_error_mm"]).pvalue:.3f}.',fontsize=9,color='#526580');save(fig,'rgb_main100_paired')
    # Figure 3: safety audit counts and per-episode maximum solver latency.
    fig,axs=plt.subplots(1,2,figsize=(12.4,5.2));fig.subplots_adjust(left=.08,right=.97,bottom=.21,top=.78,wspace=.32)
    title(fig,'Safety audit & QP solver diagnostics','Nominal RGB evaluation | 100 episodes per controller | Simulation only')
    ax=axs[0];labels=['Tracking\nlost¹','Table\ncontact²','Non-jaw\ncontact²','Return jaw\ncontact¹'];x=np.arange(4)
    for j,(df,c,label) in enumerate(((d,DLS,'DLS'),(q,QP,'QP-IK'))):
        v=[int(df.reason.isin(['tracking_lost','initial_tracking_lost']).sum()),int(df.table_hits.sum()),int(df.nonjaw_hits.sum()),int((df.return_jaw_hits>0).sum())];b=ax.bar(x+(j-.5)*w,v,w,color=c,label=label);ax.bar_label(b,padding=3,fontsize=10)
    ax.set(xticks=x,xticklabels=labels,ylim=(0,13),ylabel='Recorded count',title='A   Failure and contact audit');ax.legend(frameon=False);grid(ax)
    ax=axs[1];v=diag.sort_values('seed');ax.scatter(v.seed,v.qp_max_ms,c=np.where(v.qp_max_ms>2,'#B36C2E',QP),s=20,alpha=.85);ax.axhline(2,color='#B36C2E',linestyle='--',linewidth=1.2,label='2 ms physics step');ax.set(title='B   QP peak latency per episode',xlabel='Episode seed',ylabel='Maximum solve time (ms)',ylim=(0,max(12,1.07*v.qp_max_ms.max())));ax.legend(frameon=False,loc='upper right');grid(ax)
    fig.text(.08,.075,'¹ Episodes. ² Control-step contact flags (not distinct collision events).',fontsize=9,color='#526580');fig.text(.08,.035,f'{diag.qp_calls.sum():,} solves; weighted mean {diag.qp_total_ms.sum()/diag.qp_calls.sum():.3f} ms; {sum(diag.qp_max_ms>2)}/100 episode peaks > 2 ms. No hard real-time claim.',fontsize=9,color='#526580');save(fig,'rgb_main100_safety')
    def summary(df):
        return dict(success=int(df.unified_success.sum()),safe_return=int(df.safe_full_return_success.sum()),mean_xy_mm=float(df.xy_error_mm.mean()),table_contact_flags=int(df.table_hits.sum()))
    stats=dict(checkpoint_sha256=config['checkpoint_sha256'],scene_sha256=config['scene_sha256'],seeds=[int(d.index.min()),int(d.index.max())],dls=summary(d),qp=summary(q),mcnemar_exact_p=mp,common_safe_pairs=int(mask.sum()),mean_full_sim_s_dls=float(td.mean()),mean_full_sim_s_qp=float(tq.mean()),qp_faster_pairs=int((tq<td).sum()),full_time_exact_sign_p=float(binomtest(int((tq<td).sum()),int((tq!=td).sum())).pvalue),qp_calls=int(diag.qp_calls.sum()),qp_mean_ms=float(diag.qp_total_ms.sum()/diag.qp_calls.sum()),qp_peak_ms=float(diag.qp_max_ms.max()),qp_episodes_peak_over_2ms=int(sum(diag.qp_max_ms>2)),qp_measured_outside_calls=int(diag.qp_measured_outside_calls.sum()),qp_max_command_speed_rad_s=float(diag.qp_max_command_speed_rad_s.max()))
    (out/'rgb_main100_metrics.json').write_text(json.dumps(stats,indent=2)+'\n',encoding='utf8')
    print(json.dumps(stats,indent=2))
if __name__=='__main__':main()
