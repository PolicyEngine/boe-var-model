import sys,time,json,logging; sys.path[:0]=['src','scripts']; logging.disable(50)
import numpy as np,pandas as pd,run_external_comparison as e
from boe_var.data import load_data
s0=int(sys.argv[1]); df=load_data(sys.argv[2] if len(sys.argv)>2 else None); df=df.loc[df.index>=pd.Period('1992Q1','Q')]; est=df.loc[df.index<=pd.Period('2025Q1','Q')]; out=[]
for s in range(s0,s0+4):
    for n in(6000,40000,60000,80000,120000):
        t=time.time(); rng=np.random.default_rng(s); p,w=e.fit(est,n,4,s,rng); a,l,_,_=e.yoy_forecast(p,w,df.to_numpy(float),14,5,rng)
        out.append(dict(seed=s,n=n,acc=len(p),ess=float(e.ess(w)),sec=time.time()-t,cpi=[a[k][:,5].tolist() for k in('median','lo68','hi68')],gdp=[a[k][:,7].tolist() for k in('median','lo68','hi68')],rate=[l[k][:,3].tolist() for k in('median','lo68','hi68')])); print(s,n,out[-1]['acc'],round(out[-1]['sec'],1),flush=True)
json.dump(out,open(f'fc-{s0}.json','w'))
