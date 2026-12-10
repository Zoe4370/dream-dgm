import sys,time,os
sys.path.insert(0,'.')
from drive import *
t0=time.time(); start=int(sys.argv[1]); end=int(sys.argv[2])
for s in range(start,end):
    if os.path.exists(f'results/seed{s}.json'): continue
    if time.time()-t0>135: print('stop before',s); break
    t=time.time(); run_seed(s,24); print('done seed',s,round(time.time()-t),flush=True)
