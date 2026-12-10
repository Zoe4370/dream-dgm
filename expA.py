import gzip, json, sys, time, os
import numpy as np, jax, jax.numpy as jnp
from functools import partial
def load_idx(p,img):
    with gzip.open(p) as f: b=f.read()
    return (np.frombuffer(b,np.uint8,offset=16).reshape(-1,784)/255.).astype(np.float32) if img else np.frombuffer(b,np.uint8,offset=8).astype(np.int64)
D='data/'
Xtr=load_idx(D+'train-images-idx3-ubyte.gz',1); Ytr=load_idx(D+'train-labels-idx1-ubyte.gz',0)
Xte=load_idx(D+'t10k-images-idx3-ubyte.gz',1); Yte=load_idx(D+'t10k-labels-idx1-ubyte.gz',0)
TASKS=[(0,1),(2,3),(4,5),(6,7),(8,9)]; NPER=3000  # real samples per class per task (training)
H=256
def init_mlp(key,sizes):
    ps=[]
    for a,b in zip(sizes[:-1],sizes[1:]):
        key,k=jax.random.split(key); ps.append((jax.random.normal(k,(a,b))*np.sqrt(2/a),jnp.zeros(b)))
    return ps
def mlp(ps,x):
    for W,b in ps[:-1]: x=jax.nn.relu(x@W+b)
    W,b=ps[-1]; return x@W+b
def adam_init(p): return (jax.tree_util.tree_map(jnp.zeros_like,p),jax.tree_util.tree_map(jnp.zeros_like,p),0)
def adam_step(p,g,st,lr=1e-3,b1=.9,b2=.999):
    m,v,t=st; t=t+1
    m=jax.tree_util.tree_map(lambda m,g:b1*m+(1-b1)*g,m,g); v=jax.tree_util.tree_map(lambda v,g:b2*v+(1-b2)*g*g,v,g)
    p=jax.tree_util.tree_map(lambda p,m,v:p-lr*(m/(1-b1**t))/(jnp.sqrt(v/(1-b2**t))+1e-8),p,m,v); return p,(m,v,t)
@jax.jit
def solver_step(p,m,v,t,xb,yb,fisher,anchor,lam):
    def loss(p):
        ce=-jnp.mean(jax.nn.log_softmax(mlp(p,xb))[jnp.arange(len(yb)),yb])
        pen=sum(jnp.sum(f*(a-b)**2) for (fW,fb),(aW,ab),(W,b) in zip(fisher,anchor,p) for f,a,b in ((fW,aW,W),(fb,ab,b)))
        return ce+0.5*lam*pen
    l,g=jax.value_and_grad(loss)(p); p,(m,v,t)=adam_step(p,g,(m,v,t)); return p,m,v,t,l
def train_solver(p,X,Y,epochs,rng,fisher=None,anchor=None,lam=0.0,bs=128):
    z=jax.tree_util.tree_map(jnp.zeros_like,p)
    fisher=fisher or z; anchor=anchor or p
    m,v,t=adam_init(p)
    for e in range(epochs):
        idx=rng.permutation(len(Y))
        for i in range(0,len(idx)-bs+1,bs):
            b=idx[i:i+bs]; p,m,v,t,l=solver_step(p,m,v,t,X[b],Y[b],fisher,anchor,lam)
    return p
# ---- VAE ----
def init_vae(key,h,z):
    k=jax.random.split(key,3); return dict(enc=init_mlp(k[0],[784,h]),mu=init_mlp(k[1],[h,z]),lv=init_mlp(k[1],[h,z]),dec=init_mlp(k[2],[z,h,784]))
def enc(p,x):
    hh=jax.nn.relu(x@p['enc'][0][0]+p['enc'][0][1]); return hh@p['mu'][0][0]+p['mu'][0][1], hh@p['lv'][0][0]+p['lv'][0][1]
def dec(p,z): return mlp(p['dec'],z)
@jax.jit
def vae_step(p,m,v,t,xb,key):
    def loss(p):
        mu,lv=enc(p,xb); e=jax.random.normal(key,mu.shape); z=mu+jnp.exp(.5*lv)*e; lg=dec(p,z)
        bce=jnp.sum(jnp.maximum(lg,0)-lg*xb+jnp.log1p(jnp.exp(-jnp.abs(lg))),1); kl=-.5*jnp.sum(1+lv-mu**2-jnp.exp(lv),1)
        return jnp.mean(bce+kl)
    l,g=jax.value_and_grad(loss)(p); p,(m,v,t)=adam_step(p,g,(m,v,t),lr=1e-3); return p,m,v,t,l
def train_vae(p,X,epochs,rng,key,bs=128):
    m,v,t=adam_init(p)
    for e in range(epochs):
        idx=rng.permutation(len(X))
        for i in range(0,len(idx)-bs+1,bs):
            key,k=jax.random.split(key); p,m,v,t,l=vae_step(p,m,v,t,X[idx[i:i+bs]],k)
    return p
def vae_sample(p,n,key,z): return np.asarray(jax.nn.sigmoid(dec(p,jax.random.normal(key,(n,z)))))
@jax.jit
def vae_recon(p,x):
    mu,lv=enc(p,x); return jnp.mean((jax.nn.sigmoid(dec(p,mu))-x)**2)
def fisher_diag(p,X,n=600,seed=0):
    rng=np.random.RandomState(seed); idx=rng.choice(len(X),n,replace=False); Xs=X[idx]
    def lp(p,x):
        lg=mlp(p,x[None]); y=jnp.argmax(lg[0]); return jax.nn.log_softmax(lg)[0,y]
    g=jax.vmap(jax.grad(lp),in_axes=(None,0))(p,Xs); return jax.tree_util.tree_map(lambda a:jnp.mean(a**2,0),g)
def task_data(t,rng,pool=None):
    X,Y=(Xtr,Ytr) if pool is None else pool
    xs=[];ys=[]
    for c in TASKS[t]:
        ii=np.where(Y==c)[0]; ii=rng.choice(ii,NPER,replace=False); xs.append(X[ii]); ys.append(Y[ii])
    return np.concatenate(xs),np.concatenate(ys)
def accs(p,X,Y):
    pred=np.asarray(jnp.argmax(mlp(p,X),1)); return [float((pred[np.isin(Y,TASKS[j])]==Y[np.isin(Y,TASKS[j])]).mean()) for j in range(5)]
def run(method,seed,sol_ep=4,vae_ep=12,lam=1e4,buf=600,zdim=32,hid=400,save_samples=False,evalset=None):
    t0=time.time(); rng=np.random.RandomState(seed); key=jax.random.PRNGKey(seed)
    Xe,Ye=evalset if evalset is not None else (Xte,Yte)
    key,k=jax.random.split(key); S=init_mlp(k,[784,H,H,10]); G=None; fisher=None; anchor=None; Fcum=None
    A=np.zeros((5,5)); memX=[];memY=[]; rec=[]
    if method=='joint':
        data=[task_data(t,rng) for t in range(5)]; X=np.concatenate([d[0] for d in data]); Y=np.concatenate([d[1] for d in data])
        S=train_solver(S,X,Y,sol_ep*3,rng); a=accs(S,Xe,Ye); A[:]=np.array(a)[None]; return dict(A=A.tolist(),t=time.time()-t0)
    for t in range(5):
        X,Y=task_data(t,rng)
        if t==0 or method in('finetune','ewc'): Xt,Yt=X,Y
        elif method=='raw':
            Xt=np.concatenate([X]+memX); Yt=np.concatenate([Y]+memY)
        else:   # generative-replay variants: sample old data from previous generator, label with previous solver
            nrep=t*len(Y)
            if method=='gr_noise': Xr=np.clip(rng.normal(.5,.3,(nrep,784)),0,1).astype(np.float32)
            else:
                key,k=jax.random.split(key); Xr=vae_sample(G,nrep,k,zdim)
            Yr=np.asarray(jnp.argmax(mlp(Sold,Xr),1)); Xt=np.concatenate([X,Xr]); Yt=np.concatenate([Y,Yr])
        if method=='ewc' and t>0: S=train_solver(S,Xt,Yt,sol_ep,rng,fisher=Fcum,anchor=anchor,lam=lam)
        else: S=train_solver(S,Xt,Yt,sol_ep,rng)
        if method=='ewc':
            f=fisher_diag(S,Xt); Fcum=f if Fcum is None else jax.tree_util.tree_map(lambda a,b:a+b,Fcum,f); anchor=S
        if method=='raw':
            ii=rng.choice(len(Y),buf,replace=False); memX.append(X[ii]); memY.append(Y[ii])
        if method.startswith('gr_') and method!='gr_noise':
            key,k=jax.random.split(key); G0=init_vae(k,hid,zdim) if t==0 else G
            key,k=jax.random.split(key); G=train_vae(G0,Xt if t==0 else np.concatenate([X,Xr]),vae_ep,rng,k)
        A[t]=accs(S,Xe,Ye); Sold=S
    out=dict(A=A.tolist(),t=time.time()-t0)
    if method.startswith('gr_') and method!='gr_noise':
        x1=Xte[np.isin(Yte,TASKS[0])]; out['recon_task1']=float(vae_recon(G,x1))
        if save_samples:
            key,k=jax.random.split(key); np.save(f'res_expA/samples_{method}_s{seed}.npy',vae_sample(G,40,k,zdim))
    return out
METHODS={'finetune':{},'ewc':dict(lam=1e6),'raw':{},'gr_z32':dict(zdim=32,hid=400),'gr_z8':dict(zdim=8,hid=200),'gr_z2':dict(zdim=2,hid=64),'gr_noise':{},'joint':{}}
if __name__=='__main__':
    os.makedirs('res_expA',exist_ok=True)
    seeds=[int(s) for s in sys.argv[1].split(',')]; ms=sys.argv[2].split(',')
    for s in seeds:
        for m in ms:
            f=f'res_expA/{m}_s{s}.json'
            if os.path.exists(f): continue
            kw=dict(METHODS[m]); mm='gr_'+m.split('_')[1] if m.startswith('gr_') and m!='gr_noise' else m
            r=run(m if m=='gr_noise' else (m if not m.startswith('gr_') else m),s,save_samples=(m.startswith('gr_') and m!='gr_noise' and s==0),**kw)
            json.dump(r,open(f,'w')); A=np.array(r['A']); print(m,s,'final avg acc',round(A[4].mean(),3),'time',round(r['t'],1),flush=True)
