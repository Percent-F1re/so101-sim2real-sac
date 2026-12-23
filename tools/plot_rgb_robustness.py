"""Generate RGB robustness README figures from controller/profile summary CSVs.
No simulation dependencies. Use from the project root; optional path arguments.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Patch

PROFILES = ['nominal','mass','friction','object_xy','target_xy','latency','combined_mild','combined_hard']
LABELS = ['Nominal','Mass','Friction','Object XY','Target XY','Latency','Combined\nMild','Combined\nHard']
DLS, QP = '#526580', '#087F8C'
INK, MUTED, GRID = '#172638', '#526580', '#E3E8EF'

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--nominal', default='assets/data/nominal_summary.csv')
    p.add_argument('--robustness', default='assets/data/robustness_summary.csv')
    p.add_argument('--out', default='assets/figures')
    a=p.parse_args(); out=Path(a.out); out.mkdir(parents=True,exist_ok=True)
    df=pd.concat([pd.read_csv(a.nominal),pd.read_csv(a.robustness)],ignore_index=True)
    keys={(c,s) for c in ['dls','qp'] for s in PROFILES}
    if len(df)!=16 or set(zip(df.controller,df.profile))!=keys or not (df.episodes==100).all():
        raise ValueError('Expected exactly 100 episodes in each of 16 controller/profile groups')
    if df.model_sha256.nunique()!=1: raise ValueError('Checkpoint hash mismatch')
    for key in ['home_geometry','home_descent_mode','rgb_return_vision']:
        if df[key].nunique()!=1: raise ValueError(f'Inconsistent {key}')
    for c in ['dls','qp']:
        values=[json.loads(s) for s in df.loc[df.controller==c,'controller_runtime']]
        if any(v!=values[0] for v in values): raise ValueError(f'Runtime mismatch: {c}')
    d,q=[df[df.controller==c].set_index('profile').loc[PROFILES] for c in ['dls','qp']]
    rates=['physical_success_rate','online_success_rate','unified_success_rate','lift_rate','transfer_rate','contact_rate','safe_full_return_rate','tracking_lost_rate','return_home_rate']
    for key in rates:
        v=df[key].to_numpy(float)
        if not (np.isfinite(v).all() and ((v>=0)&(v<=1)).all() and np.allclose(v*df.episodes,np.round(v*df.episodes))):
            raise ValueError(f'Invalid count/rate: {key}')
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False,'axes.labelcolor':'#28374B','xtick.color':'#28374B','ytick.color':'#28374B','text.color':INK,'axes.titleweight':'bold','axes.edgecolor':'#CBD5E1','svg.fonttype':'none','figure.facecolor':'white','axes.facecolor':'white'})
    x=np.arange(8); w=.35
    def save(fig,name):
        for ext in ['png','svg']: fig.savefig(out/f'{name}.{ext}',dpi=180,facecolor='white',bbox_inches='tight',pad_inches=.22)
        plt.close(fig)
    def setup(fig,title,subtitle,footer):
        fig.suptitle(title,x=.07,y=.985,ha='left',fontsize=20,fontweight='bold')
        fig.text(.07,.929,subtitle,fontsize=11,color=MUTED)
        fig.text(.07,.025,footer,fontsize=9,color=MUTED)
    def grid(ax):
        ax.grid(axis='y',color=GRID,linewidth=.8); ax.set_axisbelow(True)
        ax.axvline(.5,color='#BFCAD6',lw=1,ls='--',zorder=0)
    def bars(ax,key,scale,fmt,ylim,ylabel,title):
        for j,(fr,c,lab) in enumerate([(d,DLS,'DLS'),(q,QP,'QP-IK')]):
            v=fr[key].to_numpy()*scale
            b=ax.bar(x+(j-.5)*w,v,w,color=c,label=lab)
            ax.bar_label(b,labels=[fmt.format(a) for a in v],padding=3,fontsize=9,color=c)
        ax.set(xticks=x,xticklabels=LABELS,ylim=ylim,ylabel=ylabel,title=title);grid(ax)
    def legend(fig): fig.legend(handles=[Patch(color=DLS,label='DLS'),Patch(color=QP,label='LeRobot + PlaCo QP-IK')],loc='upper right',bbox_to_anchor=(.97,.89),ncol=2,frameon=False,fontsize=10)
    fig,axs=plt.subplots(2,1,figsize=(13.0,8.1),gridspec_kw={'height_ratios':[1.65,1]});fig.subplots_adjust(left=.08,right=.98,top=.79,bottom=.13,hspace=.42)
    setup(fig,'RGB robustness across eight evaluation profiles','Frozen SAC | SO-ARM 101 | 100 episodes per controller per profile | 1,600 episodes','Nominal: archived benchmark. Disturbed profiles: summary CSV. Differences are descriptive, not paired significance tests.')
    bars(axs[0],'unified_success_rate',100,'{:.0f}%',(0,116),'Unified success (%)','A   Task success'); axs[0].set_yticks([0,25,50,75,100]); legend(fig)
    diff=100*(q.unified_success_rate-d.unified_success_rate).to_numpy()
    b=axs[1].bar(x,diff,width=.53,color=[QP if v>0 else '#BFCAD6' for v in diff]);axs[1].scatter(x[diff==0],diff[diff==0],color='#7F91A5',s=25,zorder=3)
    axs[1].bar_label(b,labels=[f'{v:+.0f}' if v else '0' for v in diff],padding=4,fontsize=10);axs[1].set(xticks=x,xticklabels=LABELS,ylim=(-.7,8.8),yticks=[0,2,4,6,8],ylabel='QP − DLS (pp)',title='B   Observed success-rate difference');grid(axs[1]);axs[1].axhline(0,color='#A8B5C4',lw=1)
    save(fig,'rgb_robustness_overview')
    fig,axs=plt.subplots(1,2,figsize=(13.5,6.0));fig.subplots_adjust(left=.13,right=.95,top=.77,bottom=.15,wspace=.16)
    setup(fig,'Task milestones and safe full return','Percentage of all episodes reaching each milestone | not conditional stage-transition rates','A low early-stage rate can explain reduced downstream success; exact failure sequences require episode-level traces.')
    cols=['contact_rate','lift_rate','transfer_rate','unified_success_rate','safe_full_return_rate']; ticks=['Contact','Lift','Transfer','Unified\nsuccess','Safe full\nreturn']; cmap=LinearSegmentedColormap.from_list('rates',['#EDF1F5','#A5D5D9','#087F8C'])
    for j,(ax,fr,lab) in enumerate(zip(axs,[d,q],['A   DLS','B   LeRobot QP-IK'])):
        v=fr[cols].to_numpy()*100;im=ax.imshow(v,aspect='auto',vmin=0,vmax=100,cmap=cmap)
        ax.set(xticks=np.arange(5),xticklabels=ticks,yticks=x,yticklabels=[s.replace('\n',' ') for s in LABELS],title=lab)
        if j: ax.tick_params(labelleft=False)
        ax.tick_params(length=0)
        for i in range(8):
            for k in range(5): ax.text(k,i,f'{v[i,k]:.0f}%',ha='center',va='center',fontsize=11,fontweight='medium',color='white' if v[i,k]>=76 else INK)
        ax.set_xticks(np.arange(-.5,5,1),minor=True);ax.set_yticks(np.arange(-.5,8,1),minor=True);ax.grid(which='minor',color='white',lw=2);ax.tick_params(which='minor',length=0)
        for s in ax.spines.values():s.set_visible(False)
    save(fig,'rgb_robustness_milestones')
    fig,axs=plt.subplots(2,1,figsize=(13.0,8.0));fig.subplots_adjust(left=.08,right=.98,top=.79,bottom=.13,hspace=.43)
    setup(fig,'Placement error and vision-related terminations','All-episode mean final cube XY error, including failed runs | tracking-loss termination rate','These are aggregate outcomes, not successful-only placement accuracy or raw camera detection dropout rates.')
    bars(axs[0],'mean_xy_error_mm',1,'{:.1f}',(0,29),'Final XY error (mm)','A   Mean final cube XY error');legend(fig)
    bars(axs[1],'tracking_lost_rate',100,'{:.0f}%',(0,25),'Tracking lost (%)','B   Tracking-loss terminations');axs[1].set_yticks([0,5,10,15,20,25])
    save(fig,'rgb_robustness_error_tracking')
    fig,axs=plt.subplots(2,1,figsize=(13.0,7.9),gridspec_kw={'height_ratios':[1,1.15]});fig.subplots_adjust(left=.08,right=.98,top=.81,bottom=.13,hspace=.43)
    setup(fig,'QP solver timing under RGB disturbances','LeRobot + PlaCo QP-IK V1.2.4 | recorded solve latency, not end-to-end task time','All profiles report zero speed-bound fraction. Per-call deadline misses and full-loop timing cannot be inferred from summaries.')
    for ax,key,lim,title,fmt in [(axs[0],'qp_mean_solve_ms',(.0,.56),'A   Mean solve time (call-weighted within each profile)','{:.3f}'),(axs[1],'qp_max_solve_ms',(0,15.8),'B   Maximum recorded solve time','{:.2f}')]:
        v=q[key].to_numpy(); b=ax.bar(x,v,width=.56,color=QP if key=='qp_mean_solve_ms' else '#B57738');ax.bar_label(b,labels=[fmt.format(s) for s in v],padding=3,fontsize=10);ax.set(xticks=x,xticklabels=LABELS,ylim=lim,ylabel='Milliseconds',title=title);grid(ax)
    axs[1].axhline(2,color='#9A4D28',ls='--',lw=1.5);axs[1].text(7.46,2.25,'2 ms physics step',color='#9A4D28',ha='right',fontsize=10)
    save(fig,'rgb_robustness_solver')
    def stats(fr):
        return dict(episodes=int(fr.episodes.sum()),unified_successes=int(round((fr.unified_success_rate*fr.episodes).sum())),safe_full_returns=int(round((fr.safe_full_return_rate*fr.episodes).sum())),tracking_loss_terminations=int(round((fr.tracking_lost_rate*fr.episodes).sum())),false_online_successes=int(fr.false_online_success_count.sum()),return_attempts=int(fr.return_attempted_count.sum()),successful_returns=int(round((fr.return_home_rate*fr.episodes).sum())),return_jaw_contact_episodes=int(fr.return_jaw_contact_episode_count.sum()),mean_final_xy_mm=float(np.average(fr.mean_xy_error_mm,weights=fr.episodes)))
    r=q.iloc[1:]; metrics={'model_sha256':df.model_sha256.iloc[0],'evidence':'Nominal archive + robustness summary only; no robustness pair audit or per-episode data supplied.','disturbed_only':{'dls':stats(d.iloc[1:]),'qp':stats(r)},'all_profiles':{'dls':stats(d),'qp':stats(q)},'qp_disturbed_only':{'calls':int(r.qp_calls.sum()),'call_weighted_mean_ms':float(np.average(r.qp_mean_solve_ms,weights=r.qp_calls)),'max_ms':float(r.qp_max_solve_ms.max())},'profiles':[{ 'profile':s,'dls_unified_success':float(d.loc[s,'unified_success_rate']),'qp_unified_success':float(q.loc[s,'unified_success_rate']),'dls_safe_full_return':float(d.loc[s,'safe_full_return_rate']),'qp_safe_full_return':float(q.loc[s,'safe_full_return_rate'])} for s in PROFILES]}
    (out/'rgb_robustness_metrics.json').write_text(json.dumps(metrics,indent=2)+'\n',encoding='utf8')
    print(json.dumps(metrics,indent=2))
if __name__=='__main__':main()
