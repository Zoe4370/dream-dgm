import json,glob,numpy as np, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from scipy.stats import wilcoxon, spearmanr
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':200})
COL={'finetune':'#9aa0a6','ewc':'#c0a060','gr_noise':'#b9b9b9','gr_z2':'#9ecae1','gr_z8':'#4a90c8','gr_z32':'#1f5f99','raw':'#d98c3a','joint':'#3a3a3a'}
LAB={'finetune':'Fine-tune','ewc':'EWC','gr_noise':'Noise replay','gr_z2':'Gen. replay\n(z=2)','gr_z8':'Gen. replay\n(z=8)','gr_z32':'Gen. replay\n(z=32)','raw':'Raw replay\n(600/task)','joint':'Joint\n(upper bound)'}
S=json.load(open('figs/expA_summary.json'))
# ---- Fig 2: expA bars + per task
M=['finetune','ewc','gr_noise','gr_z2','gr_z8','gr_z32','raw','joint']
fig,ax=plt.subplots(1,2,figsize=(10.5,3.6),gridspec_kw={'width_ratios':[1.25,1]})
for i,m in enumerate(M):
    f=S[m]['finals']; ax[0].bar(i,np.mean(f),color=COL[m],width=.7); ax[0].errorbar(i,np.mean(f),np.std(f,ddof=1),color='k',capsize=3,lw=1)
    ax[0].scatter(np.full(len(f),i)+np.linspace(-.18,.18,len(f)),f,s=7,color='k',zorder=3,alpha=.6)
ax[0].set_xticks(range(len(M))); ax[0].set_xticklabels([LAB[m] for m in M],fontsize=6.8); ax[0].set_ylabel('Final accuracy, all 10 classes'); ax[0].set_ylim(0,1)
ax[0].set_title('Class-incremental Fashion-MNIST (5 seeds)',fontsize=9)
w=.13; tasks=['T1\n(0,1)','T2\n(2,3)','T3\n(4,5)','T4\n(6,7)','T5\n(8,9)']
for j,m in enumerate(['finetune','gr_z2','gr_z8','gr_z32','raw','joint']):
    ax[1].bar(np.arange(5)+(j-2.5)*w,S[m]['pertask'],w,color=COL[m],label=LAB[m].replace('\n',' '))
ax[1].set_xticks(range(5)); ax[1].set_xticklabels(tasks,fontsize=7); ax[1].set_ylabel('Accuracy after training on T5'); ax[1].legend(fontsize=6,frameon=False,ncol=2,loc='upper left',bbox_to_anchor=(0,1.02)); ax[1].set_ylim(0,1.15)
ax[1].set_title('Older tasks decay as generator error compounds',fontsize=9)
plt.tight_layout(); plt.savefig('figs/fig_expA_bars.png'); plt.close()
# ---- Fig 3: samples
import expA
fig,ax=plt.subplots(1,4,figsize=(10.5,2.7))
rng=np.random.RandomState(0); real=expA.Xte[rng.choice(10000,40,replace=False)]
def grid(a): return np.vstack([np.hstack([a[r*8+c].reshape(28,28) for c in range(8)]) for r in range(5)])
ax[0].imshow(grid(real),cmap='gray'); ax[0].set_title('Real test images',fontsize=9)
for a,(m,t) in zip(ax[1:],[('gr_z2','z=2 (64 hidden)'),('gr_z8','z=8 (200 hidden)'),('gr_z32','z=32 (400 hidden)')]):
    a.imshow(grid(np.load(f'res_expA/samples_{m}_s0.npy')),cmap='gray'); a.set_title('Generator after task 5: '+t,fontsize=8)
for a in ax: a.axis('off')
plt.tight_layout(); plt.savefig('figs/fig_expA_samples.png'); plt.close()
# ---- Fig 4: heatmaps
fig,ax=plt.subplots(1,4,figsize=(11,2.8))
for a,m in zip(ax,['finetune','gr_z32','raw','joint']):
    A=np.array(json.load(open(f'res_expA/{m}_s0.json'))['A']); im=a.imshow(A,vmin=0,vmax=1,cmap='viridis')
    a.set_title(LAB[m].replace('\n',' '),fontsize=9); a.set_xlabel('Evaluated task'); a.set_ylabel('After training task')
    a.set_xticks(range(5)); a.set_xticklabels(range(1,6)); a.set_yticks(range(5)); a.set_yticklabels(range(1,6))
    for i in range(5):
        for j in range(5): a.text(j,i,f'{A[i,j]:.2f}'.lstrip('0') if A[i,j]<1 else '1.0',ha='center',va='center',fontsize=6,color='w' if A[i,j]<.6 else 'k')
plt.tight_layout(); plt.savefig('figs/fig_expA_heat.png'); plt.close()
# ---- Exp B
R=[json.load(open(f)) for f in sorted(glob.glob('results/seed*.json'))]
C=['base','anchor','raw','dream_hi','dream_mid','dream_lo']
CL={'base':'DGM','anchor':'+Anchor','raw':'+Raw replay','dream_hi':'+Dream (GMM)','dream_mid':'+Dream (diag.)','dream_lo':'+Dream (noisy)'}
def met(r,c):
    P=r['phases']; h=r['conds'][c]['hold']; p1,p2,p3=P
    return dict(forget=np.mean([h[0][t] for t in p1])-np.mean([h[2][t] for t in p1]),p1=np.mean([h[2][t] for t in p1]),new=np.mean([h[2][t] for t in p3]),all=np.mean([h[2][t] for t in p1+p2+p3]))
MM={c:{k:np.array([met(r,c)[k] for r in R]) for k in ['forget','p1','new','all']} for c in C}
rb=np.random.RandomState(0)
def boot(d): 
    b=[rb.choice(d,len(d)).mean() for _ in range(5000)]; return np.percentile(b,[2.5,97.5])
stats={}
for c in C:
    d=MM[c]['all']-MM['base']['all']; d1=MM[c]['p1']-MM['base']['p1']; dn=MM[c]['new']-MM['base']['new']
    p=wilcoxon(d).pvalue if c!='base' else None
    stats[c]=dict(all=float(MM[c]['all'].mean()),p1=float(MM[c]['p1'].mean()),new=float(MM[c]['new'].mean()),forget=float(MM[c]['forget'].mean()),forget_se=float(MM[c]['forget'].std(ddof=1)/np.sqrt(len(R))),
      d_all=float(d.mean()),d_all_ci=boot(d).tolist() if c!='base' else None,d_p1=float(d1.mean()),d_p1_ci=boot(d1).tolist() if c!='base' else None,d_new=float(dn.mean()),p=float(p) if p else None,wins=int((d>0).sum()))
fig,ax=plt.subplots(1,3,figsize=(11,3.3),sharey=False)
for a,(k,t) in zip(ax,[('all','All 13 tasks'),('p1','Phase 1 tasks (retention)'),('new','Phase 3 tasks (new)')]):
    for i,c in enumerate(C[1:]):
        d=(MM[c][k]-MM['base'][k])*100; col={'anchor':'#c0a060','raw':'#d98c3a','dream_hi':'#1f5f99','dream_mid':'#4a90c8','dream_lo':'#9ecae1'}[c]
        a.scatter(np.full(len(d),i)+np.linspace(-.15,.15,len(d)),d,s=9,color=col,alpha=.7); a.errorbar(i,d.mean(),d.std(ddof=1)/np.sqrt(len(d)),color='k',marker='_',markersize=14,capsize=3,lw=1.2)
    a.axhline(0,color='k',lw=.7); a.set_xticks(range(5)); a.set_xticklabels([CL[c] for c in C[1:]],rotation=30,ha='right',fontsize=7); a.set_title(t,fontsize=9)
ax[0].set_ylabel('Held-out accuracy minus plain DGM\n(percentage points, paired by seed)')
plt.tight_layout(); plt.savefig('figs/fig_expB_delta.png'); plt.close()
fidv={g:np.array([r['fidelity'][g]['mean'] for r in R]) for g in ['hi','mid','lo']}
xs=[];ys=[]
fig,ax=plt.subplots(1,2,figsize=(8.6,3.2),gridspec_kw={'width_ratios':[1,1.2]})
for i,g in enumerate(['hi','mid','lo']):
    ax[0].bar(i,fidv[g].mean(),color=['#1f5f99','#4a90c8','#9ecae1'][i]); ax[0].errorbar(i,fidv[g].mean(),fidv[g].std(ddof=1)/np.sqrt(len(R)),color='k',capsize=3); ax[0].scatter(np.full(len(R),i),fidv[g],s=8,color='k',alpha=.5)
ax[0].set_xticks(range(3)); ax[0].set_xticklabels(['GMM','Diagonal','Noisy labels']); ax[0].set_ylabel('Spearman: agent rank on dream vs real task'); ax[0].set_title('Measured dream fidelity',fontsize=9); ax[0].axhline(0,color='k',lw=.6)
for g,c,col in [('hi','dream_hi','#1f5f99'),('mid','dream_mid','#4a90c8'),('lo','dream_lo','#9ecae1')]:
    d=(MM[c]['all']-MM['base']['all'])*100; ax[1].scatter(fidv[g],d,color=col,s=22,label=CL[c]); xs+=list(fidv[g]); ys+=list(d)
rho=spearmanr(xs,ys); ax[1].axhline(0,color='k',lw=.6); ax[1].set_xlabel('Fidelity of that run\'s generator (phase-1 tasks)'); ax[1].set_ylabel('Gain over plain DGM (pp)'); ax[1].legend(fontsize=7,frameon=False)
ax[1].set_title(f'Per-seed gain vs fidelity (Spearman {rho.correlation:.2f}, p={rho.pvalue:.2f}, n={len(xs)})',fontsize=8)
plt.tight_layout(); plt.savefig('figs/fig_expB_fid.png'); plt.close()
stats['fid']={g:[float(fidv[g].mean()),float(fidv[g].std(ddof=1))] for g in fidv}; stats['fid_rho']=[float(rho.correlation),float(rho.pvalue)]; stats['n']=len(R); stats['seeds']=[r['seed'] for r in R]
# archive tree seed 0
r=R[0]['conds']['base']['archive']; n=len(r); par={a['id']:a['parent'] for a in r}; kids={}
for a in r: kids.setdefault(a['parent'],[]).append(a['id'])
depth={0:0}
for a in r:
    if a['id']>0: depth[a['id']]=depth[a['parent']]+1
xpos={}; cnt=[0]
def lay(i):
    if i not in kids: xpos[i]=cnt[0]; cnt[0]+=1; return
    for c in kids[i]: lay(c)
    xpos[i]=np.mean([xpos[c] for c in kids[i]])
import sys; sys.setrecursionlimit(10000); lay(0)
fig,ax=plt.subplots(figsize=(10,3.4))
for a in r:
    if a['id']>0: ax.plot([xpos[a['parent']],xpos[a['id']]],[-depth[a['parent']],-depth[a['id']]],color='#bbb',lw=.7,zorder=1)
pc={0:'#3a3a3a',1:'#4a90c8',2:'#d98c3a'}
for a in r: ax.scatter(xpos[a['id']],-depth[a['id']],s=14,color=pc[a['phase']],zorder=2)
ax.set_xticks([]); ax.set_ylabel('Depth below seed agent'); ax.spines['bottom'].set_visible(False)
for ph,l in [(0,'Phase 1 (+ seed)'),(1,'Phase 2'),(2,'Phase 3')]: ax.scatter([],[],color=pc[ph],label=l,s=14)
ax.legend(frameon=False,fontsize=8,ncol=3,loc='lower right'); ax.set_title('Archive lineage of one run (seed 0, plain DGM): 73 agents, colored by the phase in which each was created',fontsize=9)
plt.tight_layout(); plt.savefig('figs/fig_expB_tree.png'); plt.close()
json.dump(stats,open('figs/expB_stats.json','w'),indent=1)
for c in C: print(c,{k:(np.round(v,4) if not isinstance(v,list) else np.round(v,4).tolist()) for k,v in stats[c].items() if v is not None})
print(stats['fid'],stats['fid_rho'],stats['n'])
