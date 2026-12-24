"""ESS by draw count for the hosted recipe (corrected weights), several seeds; then runtime at chosen counts."""
import sys,time,json; sys.path[:0]=['src','scripts']
import warnings,logging; warnings.filterwarnings('ignore'); logging.disable(50)
import numpy as np,pandas as pd
from boe_var.bvar import BVAR
from boe_var.data import load_data
from boe_var.identification import identify,ess
from run_irf_reference import covid_dummies
df=load_data(); df=df.loc[df.index>=pd.Period("1992Q1","Q")]; est=df.loc[df.index<=pd.Period("2025Q1","Q")]
NS=[2000,3000,3500,4000,4500,5000,5500,6000,7000,8000]
m=BVAR(est.to_numpy(float),lags=4,dummies=covid_dummies(est.index))
for seed in range(8):
    t=time.time(); D=m.sample_posterior(8000,seed=seed); pos={id(d):i for i,d in enumerate(D)}
    tr=identify(D,rng=np.random.default_rng(seed)); ix=np.array([pos[id(a[0])] for a in tr]); w=np.array([a[2] for a in tr])
    print(seed,[(n,int((ix<n).sum()),round(float(ess(w[ix<n])),1)) for n in NS],round(time.time()-t,1),flush=True)

# Runtime of the whole hosted recipe (fit, identify, 5 paths a draw, 12 quarters), seed 0.
from boe_var import analysis,forecast
y=df.to_numpy(float)
for n in (2000,4000,4500,5000,6000):
    t=time.time(); D=BVAR(est.to_numpy(float),lags=4,dummies=covid_dummies(est.index)).sample_posterior(n,seed=0)
    tr=identify(D,rng=np.random.default_rng(0)); w=np.array([a[2] for a in tr]); t1=time.time()-t
    rng=np.random.default_rng(1); P=[forecast.yoy(np.vstack([y[-4:],forecast.sample_forecast(d,y,horizons=12,rng=rng)])) for d,_,_ in tr for _ in range(5)]
    analysis.aggregate(P,weights=np.repeat(w,5)); print('RUNTIME',n,len(w),round(float(ess(w)),1),'estimate',round(t1,1),'total',round(time.time()-t,1),flush=True)
