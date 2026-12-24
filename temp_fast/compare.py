"""Hosted recipe timings, and old against new weights on the hosted seed."""
import sys,time; sys.path[:0]=['src','scripts','tests']
import warnings,logging; warnings.filterwarnings('ignore'); logging.disable(50)
import numpy as np,pandas as pd
from boe_var import analysis,forecast,identification as ident
from boe_var.bvar import BVAR
from boe_var.data import load_data
from run_irf_reference import covid_dummies
from test_arrw_weight import _full_jacobian_log_weight
df=load_data(); df=df.loc[df.index>=pd.Period("1992Q1","Q")]; est=df.loc[df.index<=pd.Period("2025Q1","Q")]; y=df.to_numpy(float)
def run(n):
    t=time.time(); D=BVAR(est.to_numpy(float),lags=4,dummies=covid_dummies(est.index)).sample_posterior(n,seed=0); t0=time.time()-t
    rng=np.random.default_rng(0); tr=ident.identify(D,rng=rng); t1=time.time()-t
    w=np.array([a[2] for a in tr]); r=np.random.default_rng(1)
    P=[forecast.yoy(np.vstack([y[-4:],forecast.sample_forecast(d,y,horizons=12,rng=r)])) for d,_,_ in tr for _ in range(5)]
    b=analysis.aggregate(P,weights=np.repeat(w,5)); return tr,w,b,rng.bit_generator.state,(round(t0,1),round(t1-t0,1),round(time.time()-t,1))
for n in map(int,sys.argv[2:]):
    tr,w,b,st,tm=run(n); print('NEW draws',n,'accepted',len(tr),'ESS',round(ident.ess(w),1),'sample/identify/total s',tm,flush=True)
n=int(sys.argv[1]); new=run(n); fast=ident.log_importance_weight; ident.log_importance_weight=_full_jacobian_log_weight; old=run(n)
print('OLD draws',n,'accepted',len(old[0]),'ESS',round(ident.ess(old[1]),1),'sample/identify/total s',old[4])
print('B identical',all(np.array_equal(a[1],c[1]) and np.array_equal(a[0].Sigma,c[0].Sigma) and np.array_equal(a[0].Pi,c[0].Pi) for a,c in zip(new[0],old[0])),'| generator state identical',new[3]==old[3])
print('largest relative weight difference',np.abs(new[1]/old[1]-1).max(),'| largest band difference',max(np.abs(new[2][k]-old[2][k]).max() for k in new[2]))
