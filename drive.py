import sys, json, time, random, copy, os
sys.path.insert(0,'.')
from dgm_ml import *
from prep import load_all
CONDS=['base','anchor','raw','dream_hi','dream_mid','dream_lo']
KEEP=['ionosphere','sonar','glass','pima','seeds','ecoli','abalone','wine','phoneme','german','digits','bcancer','titanic']
def run_seed(seed,iters,conds=CONDS,out='results'):
    t0=time.time(); os.makedirs(out,exist_ok=True)
    T=load_all(); tasks=[Task(n,*T[n]) for n in KEEP]
    rr=random.Random(1000+seed); order=tasks[:]; rr.shuffle(order)
    P=[order[:5],order[5:9],order[9:]]
    cache={}; run=Run(P,seed,cache)
    res=dict(seed=seed,iters=iters,phases=[[t.name for t in p] for p in P],conds={})
    # ---- phase 1 (shared by all conditions) ----
    r=random.Random(seed*7+1)
    arch=[dict(id=0,parent=-1,src=SEED_SRC,ops=[],phase=0,nchild=0,sc=0)]
    obj=run.objective('base',0)
    arch=run_phase(arch,obj,iters,r,0,'p1')
    res['phase1_archive']=[dict(id=a['id'],parent=a['parent'],ops=a['ops'],phase=a['phase'],sc=a['sc']) for a in arch]
    dep1=max(arch,key=lambda a:a['sc']); res['seed_hold']={t.name:hold_score(SEED_SRC,t) for t in P[0]}
    res['dep1']={'src':dep1['src'],'hold':{t.name:hold_score(dep1['src'],t) for t in P[0]}}
    # fidelity of dream generators on phase-1 tasks over the phase-1 archive
    fid={}
    for g in ['hi','mid','lo']:
        rhos=[]
        for t in P[0]:
            dt=run.dream(t,g); a=[run.comp(x['src'],t) for x in arch]; b=[run.comp(x['src'],dt) for x in arch]
            rho=spearmanr(a,b).correlation; rhos.append(0.0 if np.isnan(rho) else float(rho))
        fid[g]=dict(mean=float(np.mean(rhos)),per_task=dict(zip([t.name for t in P[0]],rhos)))
    res['fidelity']=fid; res['t_phase1']=time.time()-t0
    # ---- phases 2,3 per condition ----
    for cond in conds:
        A=copy.deepcopy(arch); rec=dict(deployed=[],hold=[])
        ref=dep1['src']; rec['deployed'].append(dep1['src']); rec['hold'].append({t.name:res['dep1']['hold'][t.name] for t in P[0]})
        for ph in (1,2):
            r=random.Random(seed*7+10+ph)
            obj=run.objective(cond,ph,ref_src=ref)
            A=run_phase(A,obj,iters,r,ph,cond)
            dep=max(A,key=lambda a:a['sc'])
            seen=[t for p in range(ph+1) for t in P[p]]
            rec['deployed'].append(dep['src']); rec['hold'].append({t.name:hold_score(dep['src'],t) for t in seen}); ref=dep['src']
        rec['archive_size']=len(A); rec['archive']=[dict(id=a['id'],parent=a['parent'],ops=a['ops'],phase=a['phase']) for a in A]
        rec['t']=time.time()-t0
        res['conds'][cond]=rec
    json.dump(res,open(f'{out}/seed{seed}.json','w'))
    return res
if __name__=='__main__':
    seed=int(sys.argv[1]); iters=int(sys.argv[2]); conds=sys.argv[3].split(',') if len(sys.argv)>3 else CONDS
    t=time.time(); r=run_seed(seed,iters,conds,out=sys.argv[4] if len(sys.argv)>4 else 'results')
    print('seed',seed,'time',round(time.time()-t,1),'phase1',round(r['t_phase1'],1))
    for c,v in r['conds'].items():
        h=v['hold']; print(c,v['archive_size'],[round(np.mean(list(x.values())),3) for x in h],round(v['t'],1))
    print('fid',{g:round(v['mean'],2) for g,v in r['fidelity'].items()})
