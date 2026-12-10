"""DGM-structured self-modification testbed on real tabular tasks.
Agent = Python source (def build(n,d,k)) mutated at AST level, validated by execution,
kept in an archive, parents sampled DGM-style (performance x novelty)."""
import ast, copy, hashlib, math, random, time, difflib, warnings, json, sys, os
import numpy as np
warnings.filterwarnings('ignore')
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler, QuantileTransformer, PowerTransformer
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, VarianceThreshold, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import train_test_split
from sklearn.datasets import make_classification
from scipy.stats import spearmanr

NS_NAMES = dict(make_pipeline=make_pipeline, StandardScaler=StandardScaler, MinMaxScaler=MinMaxScaler,
  RobustScaler=RobustScaler, QuantileTransformer=QuantileTransformer, PowerTransformer=PowerTransformer,
  PCA=PCA, SelectKBest=SelectKBest, VarianceThreshold=VarianceThreshold, f_classif=f_classif,
  LogisticRegression=LogisticRegression, KNeighborsClassifier=KNeighborsClassifier, SVC=SVC,
  RandomForestClassifier=RandomForestClassifier, ExtraTreesClassifier=ExtraTreesClassifier,
  DecisionTreeClassifier=DecisionTreeClassifier, GaussianNB=GaussianNB,
  LinearDiscriminantAnalysis=LinearDiscriminantAnalysis)
BUILTINS = dict(max=max, min=min, int=int, float=float, abs=abs, round=round)
SEED_SRC = ("def build(n, d, k):\n"
            "    return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=200))\n")
CLAMP = dict(C=(1e-3,1e3,False), n_neighbors=(1,40,True), max_depth=(2,20,True), n_estimators=(10,100,True),
             n_components=(0.5,0.999,False), threshold=(0.0,1.0,False), n_quantiles=(10,200,True),
             k=(0.15,1.0,False), max_iter=(50,500,True), min_samples_leaf=(1,20,True))

def est_snip(r):
    c = r.choice(range(8))
    if c==0: return f"LogisticRegression(C={10**r.uniform(-2,2):.3g}, max_iter=200)"
    if c==1: return f"KNeighborsClassifier(n_neighbors={r.choice([3,5,7,11,15])}, weights='{r.choice(['uniform','distance'])}')"
    if c==2: return f"SVC(C={10**r.uniform(-1,2):.3g}, kernel='{r.choice(['rbf','rbf','linear'])}')"
    if c==3: return f"RandomForestClassifier(n_estimators={r.choice([20,40,80])}, max_depth={r.choice([4,6,10,None])}, random_state=0)"
    if c==4: return f"ExtraTreesClassifier(n_estimators={r.choice([20,40,80])}, max_depth={r.choice([4,6,10,None])}, random_state=0)"
    if c==5: return f"DecisionTreeClassifier(max_depth={r.choice([3,5,8,12])}, random_state=0)"
    if c==6: return "GaussianNB()"
    return "LinearDiscriminantAnalysis()"
def pre_snip(r):
    c = r.choice(range(9))
    return ["StandardScaler()","MinMaxScaler()","RobustScaler()","QuantileTransformer(n_quantiles=50, output_distribution='normal')",
            "PowerTransformer()","PCA(n_components=0.95)","PCA(n_components=0.99, whiten=True)",
            "SelectKBest(f_classif, k=max(1, int(d * 0.6)))","VarianceThreshold(threshold=0.01)"][c]
def E(code): return ast.parse(code, mode='eval').body

def _fn(tree): return next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name=='build')
def _pipes(node):
    return [n for n in ast.walk(node) if isinstance(n, ast.Call) and getattr(n.func,'id',None)=='make_pipeline']

def mutate_once(tree, r, op=None):
    fn = _fn(tree); ret = fn.body[-1]
    pipes = _pipes(ret.value)
    op = op or r.choices(['const','swap','insert','delete','branch'], [.38,.2,.16,.1,.16])[0]
    if op=='branch':
        nif = sum(isinstance(n, ast.IfExp) for n in ast.walk(ret.value))
        if nif>=3: op='const'
        else:
            var = r.choice(['n','d','k']); thr = r.choice({'n':[150,250,400],'d':[8,12,20,40],'k':[2,3,5]}[var])
            body = copy.deepcopy(ret.value)
            for p in _pipes(body):  # diverge: mutate the copy once
                pass
            ret.value = ast.IfExp(test=ast.Compare(left=ast.Name(var, ast.Load()), ops=[ast.Gt()], comparators=[ast.Constant(thr)]),
                                  body=body, orelse=ret.value)
            sub = ast.Module(body=[ast.FunctionDef(name='build', args=fn.args, body=[ast.Return(value=body)], decorator_list=[])], type_ignores=[])
            ok = mutate_once(sub, r, op=r.choice(['const','swap','insert']))
            ret.value.body = sub.body[0].body[0].value
            return 'branch'
    pipes = _pipes(ret.value); p = r.choice(pipes)
    if op=='const':
        cands=[]
        for call in ast.walk(p):
            if isinstance(call, ast.Call):
                for kw in call.keywords:
                    if kw.arg in CLAMP:
                        for sub in ast.walk(kw.value):
                            if isinstance(sub, ast.Constant) and isinstance(sub.value,(int,float)) and not isinstance(sub.value,bool) and sub.value not in (1,) :
                                cands.append((sub, kw.arg))
        if not cands: op='swap'
        else:
            node,name = r.choice(cands); lo,hi,isint = CLAMP[name]; c=node.value
            v = c*math.exp(r.gauss(0,0.6))
            if isint:
                v = int(round(v)); v = v + (r.choice([-1,1]) if v==c else 0)
            v = min(max(v,lo),hi); node.value = int(v) if isint else float(f"{v:.4g}")
            return 'const'
    if op=='swap':
        p.args[-1] = E(est_snip(r)); return 'swap'
    if op=='insert':
        pos = r.randrange(0, len(p.args)); p.args.insert(pos, E(pre_snip(r))); return 'insert'
    if op=='delete':
        if len(p.args)>1:
            del p.args[r.randrange(0,len(p.args)-1)]; return 'delete'
        p.args[-1]=E(est_snip(r)); return 'swap'

def mutate(src, r):
    tree = ast.parse(src); ops=[]
    for _ in range(r.choices([1,2],[.7,.3])[0]): ops.append(mutate_once(tree, r))
    ast.fix_missing_locations(tree)
    return ast.unparse(tree)+"\n", ops

_build_cache={}
def get_build(src):
    h=hashlib.md5(src.encode()).hexdigest()[:10]
    if h in _build_cache: return _build_cache[h]
    ns=dict(NS_NAMES); ns['__builtins__']=BUILTINS
    try:
        exec(compile(src,'<agent>','exec'), ns); f=ns['build']
    except Exception: f=None
    _build_cache[h]=f; return f

_smoke=make_classification(120,10,n_informative=5,n_classes=3,random_state=0)
def is_valid(src):
    f=get_build(src)
    if f is None: return False
    try:
        t=time.time(); m=f(84,10,3); m.fit(_smoke[0][:84],_smoke[1][:84]); p=m.predict(_smoke[0][84:])
        return len(p)==36 and time.time()-t<3
    except Exception: return False

class Task:
    def __init__(self,name,X,y,seed=0,real=True):
        self.name=name; self.real=real
        if real:
            keep=np.isin(y,[c for c in np.unique(y) if (y==c).sum()>=12]); X,y=X[keep],y[keep]
            y=np.unique(y,return_inverse=True)[1]
            rs=(sum(map(ord,name))*7)%997
            Xp,self.Xh,yp,self.yh=train_test_split(X,y,test_size=.3,stratify=y,random_state=rs)
        else: Xp,yp=X,y; self.Xh=self.yh=None
        self.X,self.y=Xp,yp; self.d=X.shape[1]; self.k=len(np.unique(y))
        self.splits=[train_test_split(np.arange(len(yp)),test_size=.3,stratify=yp,random_state=s) for s in (0,1)]

import signal
class _TO(Exception): pass
def _h(sig,frm): raise _TO()
signal.signal(signal.SIGALRM,_h)
def _guarded(fn,*a):
    signal.setitimer(signal.ITIMER_REAL,1.5)
    try: return fn(*a)
    except _TO: return None
    finally: signal.setitimer(signal.ITIMER_REAL,0)
def dev_score(src,task):
    f=get_build(src); accs=[]
    for tr,va in task.splits:
        try:
            def _go():
                m=f(len(tr),task.d,task.k); m.fit(task.X[tr],task.y[tr]); return float((m.predict(task.X[va])==task.y[va]).mean())
            a=_guarded(_go); accs.append(0.0 if a is None else a)
        except Exception: accs.append(0.0)
    return float(np.mean(accs))
def hold_score(src,task):
    f=get_build(src)
    try:
        def _go():
            m=f(len(task.y),task.d,task.k); m.fit(task.X,task.y); return float((m.predict(task.Xh)==task.yh).mean())
        a=_guarded(_go); return 0.0 if a is None else a
    except Exception: return 0.0

def make_dream(task, gen, seed):
    """Fit a class-conditional generator on the task's pool data and sample a synthetic task."""
    rs=np.random.RandomState(seed); mu=task.X.mean(0); sd=task.X.std(0)+1e-6; Z=(task.X-mu)/sd
    Xs=[];ys=[]; n_tot=len(task.y)
    for c in range(task.k):
        Zc=Z[task.y==c]; nc=max(6,int(round(n_tot*len(Zc)/n_tot)))
        if gen=='hi' and len(Zc)>=3*task.d:
            g=GaussianMixture(min(3,len(Zc)//(2*task.d)+1),covariance_type='full',reg_covar=1e-2,random_state=0).fit(Zc)
        else:
            g=GaussianMixture(1,covariance_type='diag',reg_covar=1e-3,random_state=0).fit(Zc)
        s=g.sample(nc)[0]; Xs.append(s); ys+= [c]*nc
    Xs=np.vstack(Xs)*sd+mu; ys=np.array(ys)
    if gen=='lo':
        flip=rs.rand(len(ys))<.35; ys=np.where(flip, rs.randint(0,task.k,len(ys)), ys)
    return Task(task.name+'~'+gen,Xs,ys,real=False)

class Run:
    def __init__(self,tasks_by_phase,seed,cache):
        self.P=tasks_by_phase; self.seed=seed; self.cache=cache; self.dreams={}
    def comp(self,src,task):
        key=(hashlib.md5(src.encode()).hexdigest()[:10],task.name)
        if key not in self.cache: self.cache[key]=dev_score(src,task)
        return self.cache[key]
    def dream(self,task,gen):
        k=(task.name,gen)
        if k not in self.dreams: self.dreams[k]=make_dream(task,gen,self.seed*31+len(self.dreams))
        return self.dreams[k]
    def objective(self,cond,phase,ref_src=None):
        cur=self.P[phase]; old=[t for p in range(phase) for t in self.P[p]]
        if cond in('base','anchor') or phase==0: comps=cur
        elif cond=='raw': comps=cur+old
        elif cond.startswith('dream_'): g=cond.split('_')[1]; comps=cur+[self.dream(t,g) for t in old]
        lam=0.15 if cond=='anchor' else 0.0
        def f(src):
            s=float(np.mean([self.comp(src,t) for t in comps]))
            if lam and ref_src: s-=lam*(1-difflib.SequenceMatcher(None,src,ref_src).ratio())
            return s
        return f

def select_parent(archive,scores,r):
    sc=np.array([scores[a['id']] for a in archive]); a0=sc.mean(); lam=30.0
    s=1/(1+np.exp(-lam*(sc-a0))); nch=np.array([a['nchild'] for a in archive]); w=s/(1+nch)
    return archive[r.choices(range(len(archive)),weights=w)[0]]

def run_phase(archive,obj,iters,r,phase,tag,log_t=None):
    for a in archive: a['sc']=obj(a['src'])
    for it in range(iters):
        scores={a['id']:a['sc'] for a in archive}
        par=select_parent(archive,scores,r)
        for _ in range(5):
            child,ops=mutate(par['src'],r)
            if child!=par['src']: break
        par['nchild']+=1
        if not is_valid(child) or any(a['src']==child for a in archive): continue
        archive.append(dict(id=len(archive),parent=par['id'],src=child,ops=ops,phase=phase,nchild=0,sc=obj(child)))
    return archive
