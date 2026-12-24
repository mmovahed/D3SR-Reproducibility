"""Generate the three manuscript figures added for R1-C10 from archived CSVs.
No MPI, training, or access to the original raw logs is needed.
Usage: python reproduce_revision_figures.py --out figures
Dependencies: matplotlib, numpy; standard library.
"""
from pathlib import Path
import argparse,csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter,MaxNLocator

SEEDS=[2026,2027,2028]
NAVY='#24618e'; ORANGE='#b85c24'; GRAY='#515765'; GREEN='#24806b'
def read(root,name):
    with (root/name).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def lookup(rows,seed,col,mode):
    a=[r for r in rows if int(r['seed'])==seed and r[col]==mode]
    assert len(a)==1,(seed,col,mode);return a[0]
def style():
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.labelsize':9,'axes.titlesize':10,
        'xtick.labelsize':8,'ytick.labelsize':8,'legend.fontsize':8,'axes.spines.top':False,
        'axes.spines.right':False,'axes.linewidth':.7,'figure.dpi':160,'pdf.fonttype':42,
        'ps.fonttype':42,'savefig.dpi':300})
def panel(ax,title):
    ax.set_title(title,loc='left',fontweight='bold',pad=8)
    ax.grid(axis='y',color='#d9dce1',lw=.55,zorder=0)
    ax.set_axisbelow(True)
def save(fig,out,name):
    fig.savefig(out/(name+'.pdf'),bbox_inches='tight',pad_inches=.05)
    fig.savefig(out/(name+'.png'),bbox_inches='tight',pad_inches=.05,dpi=180)
    plt.close(fig)
def pair(ax,data,modecol,modes,key,labels,scale=1,mult=1):
    for i,seed in enumerate(SEEDS):
        v=[float(lookup(data,seed,modecol,m)[key])*mult for m in modes]
        ax.plot([i-.13,i+.13],v,color='#9daab3',lw=1,zorder=2)
        for j,(color,marker) in enumerate([(NAVY,'o'),(ORANGE,'s')]):
            ax.scatter(i+(-.13 if j==0 else .13),v[j],s=28,c=color,marker=marker,zorder=3,
                label=labels[j] if i==0 else None)
    ax.set_xticks(range(len(SEEDS)),SEEDS)
    ax.set_xlim(-.45,2.45)
    ax.legend(loc='best',frameon=False)
def ablations(root,out):
    pol=read(root,'random_search_ablation.csv');nov=read(root,'novelty_paired_runs.csv')
    cache=read(root,'cache_paired_runs.csv');routing=read(root,'routing_paired_runs.csv')
    fig,ax=plt.subplots(2,2,figsize=(7.1,5.25),layout='constrained')
    panel(ax[0,0],'(a) Search policy')
    pair(ax[0,0],pol,'policy',('legacy','random'),'test_mae',('DDQN','Random'))
    ax[0,0].set_ylabel('Independent test MAE')
    ax[0,0].set_ylim(bottom=0)
    panel(ax[0,1],'(b) Novelty archive')
    pair(ax[0,1],nov,'novelty',('on','off'),'grammar_valid_distinct',('On','Off'))
    ax[0,1].set_ylabel('Grammar-valid distinct hashes')
    ax[0,1].set_ylim(0,285)
    ax[0,1].legend(loc='lower right',frameon=False)
    panel(ax[1,0],'(c) Cache hit composition')
    on=[lookup(cache,s,'policy','on') for s in SEEDS]
    guard=np.array([int(r['incomplete_hits'])+int(r['invalid_hits']) for r in on])
    pre=np.array([int(r['precheck_hits']) for r in on])
    fit=np.array([int(r['successful_fit_hits'])+int(r['failed_fit_hits']) for r in on])
    assert np.all(fit==0)
    x=np.arange(3)
    ax[1,0].bar(x,guard,color=NAVY,width=.53,label='Incomplete / invalid')
    ax[1,0].bar(x,pre,bottom=guard,color=ORANGE,width=.53,label='Precheck')
    for i,(g,p) in enumerate(zip(guard,pre)):
        ax[1,0].text(i,g+p+30,f'{g+p:,}',ha='center',va='bottom',fontsize=8)
    ax[1,0].set_ylim(0,max(guard+pre)*1.65)
    ax[1,0].set_xticks(x,SEEDS);ax[1,0].set_ylabel('Hits (count)')
    ax[1,0].legend(loc='upper right',frameon=False)
    ax[1,0].text(.03,.80,'Cached fit outcomes: 0',transform=ax[1,0].transAxes,va='top',fontsize=8)
    panel(ax[1,1],'(d) End-to-end time')
    c=[];h=[]
    for seed in SEEDS:
        c.append(100*(float(lookup(cache,seed,'policy','on')['wall_seconds'])/float(lookup(cache,seed,'policy','off')['wall_seconds'])-1))
        h.append(100*(float(lookup(routing,seed,'routing','hash')['wall_seconds'])/float(lookup(routing,seed,'routing','round_robin')['wall_seconds'])-1))
    ax[1,1].bar(x-.17,c,width=.32,color=NAVY,label='Cache on vs off')
    ax[1,1].bar(x+.17,h,width=.32,color=ORANGE,label='Hash vs round-robin')
    ax[1,1].axhline(0,color=GRAY,lw=.8);ax[1,1].set_xticks(x,SEEDS)
    ax[1,1].set_ylabel('Wall-time change (%)')
    ax[1,1].set_ylim(0,max(c+h)*1.47);ax[1,1].legend(loc='upper left',frameon=False)
    save(fig,out,'Fig4_Ablations')
def solver_load(root,out):
    rows=read(root,'routing_solver_load.csv')
    groups=[(s,m) for s in SEEDS for m in ('round_robin','hash')]
    fig,ax=plt.subplots(1,2,figsize=(7.1,3.05),layout='constrained')
    x=np.arange(6)
    for k,(key,title,ylabel) in enumerate([('request_share','(a) Request distribution','Share of requests (%)'),
         ('service_fraction_of_root_wall','(b) Evaluation occupancy','Service / root wall time (%)')]):
        panel(ax[k],title)
        for rank,offset,color in [(1,-.16,NAVY),(2,.16,ORANGE)]:
            v=[]
            for seed,mode in groups:
                match=[r for r in rows if int(r['seed'])==seed and r['routing']==mode and int(r['solver_rank'])==rank]
                assert len(match)==1
                v.append(100*float(match[0][key]))
            ax[k].bar(x+offset,v,width=.30,color=color,label=f'Solver {rank}')
        ax[k].set_xticks(x,['RR','H']*3);ax[k].set_ylabel(ylabel);ax[k].set_ylim(0,65)
        for i in [1.5,3.5]:ax[k].axvline(i,color='#b5bbc1',lw=.6)
        for i,s in enumerate(SEEDS):ax[k].text((2*i+.5),-.14,str(s),ha='center',va='top',transform=ax[k].get_xaxis_transform(),fontsize=8)
        ax[k].set_xlabel('Routing policy',labelpad=17)
        if k==0:ax[k].axhline(50,color=GRAY,lw=.7,ls='--')
    ax[0].legend(loc='upper center',ncols=2,frameon=False)
    save(fig,out,'Fig5_SolverLoad')
def mass(root,out):
    rows=read(root,'mass_trajectories.csv')
    fig,axs=plt.subplots(1,2,figsize=(7.1,2.8),layout='constrained')
    for a,c in zip(axs,[5,6]):
        panel(a,f'({"a" if c==5 else "b"}) Corrected Case {c}')
        colors=[NAVY,ORANGE,GREEN];styles=['-','--',':']
        ref=None
        for seed,color,ls in zip(SEEDS,colors,styles):
            rr=sorted([r for r in rows if int(r['seed'])==seed and int(r['case'])==c],key=lambda r:float(r['time']))
            assert len(rr)==101
            t=np.array([float(r['time']) for r in rr]);mass=np.array([float(r['mass']) for r in rr])
            cur=np.array([float(r['reference_mass']) for r in rr])
            if ref is None:ref=cur
            else:assert np.allclose(ref,cur,rtol=0,atol=1e-12)
            a.plot(t,mass,color=color,ls=ls,lw=1.6,label=str(seed))
        # Draw as markers to preserve the near-exact prediction below.
        a.plot(t[::10],ref[::10],color='black',marker='o',ms=2.3,ls='None',label='Reference',zorder=4)
        a.set_xlabel('Time');a.set_ylabel('Spatial mass');a.set_xlim(0,1)
        a.legend(loc='upper left',frameon=False)
    save(fig,out,'Fig6_FractionalMass')
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=Path(__file__).resolve().parent)
    p.add_argument('--out',type=Path,default=Path('figures'))
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True);style()
    ablations(a.data,a.out);solver_load(a.data,a.out);mass(a.data,a.out)
    print('Wrote Fig4_Ablations, Fig5_SolverLoad, Fig6_FractionalMass (PDF and PNG).')
