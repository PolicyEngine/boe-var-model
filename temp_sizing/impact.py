import sys; sys.path[:0]=['src','scripts']
import warnings,logging; warnings.filterwarnings('ignore'); logging.disable(50)
import numpy as np,pandas as pd
from boe_var import analysis,forecast
from boe_var.bvar import BVAR
from boe_var.data import load_data
from boe_var.identification import identify,ess
from run_irf_reference import covid_dummies
import inspect,run_irf_reference as rr
for name in ('committed','strict','alt'):
    df=load_data(f'temp_sizing/{name}.csv'); df=df.loc[df.index>=pd.Period("1992Q1","Q")]; est=df.loc[df.index<=pd.Period("2025Q1","Q")]; y=df.to_numpy(float)
    for seed in (0,1):
        tr=identify(BVAR(est.to_numpy(float),lags=4,dummies=covid_dummies(est.index)).sample_posterior(6000,seed=seed),rng=np.random.default_rng(seed)); w=np.array([t[2] for t in tr])

        G=[float(np.average([analysis.fevd(d,B,horizons=4)[i,:3,3].sum() for d,B,_ in tr],weights=w))*100 for i in(7,5)]
        rng=np.random.default_rng(1); P=[forecast.yoy(np.vstack([y[-4:],forecast.sample_forecast(d,y,horizons=12,rng=rng)])) for d,_,_ in tr for _ in range(5)]
        b=analysis.aggregate(P,weights=np.repeat(w,5)); c=lambda k,i:[round(float(forecast.log_to_simple_pct(b[k][h,i])),2) for h in(0,3,7,11)]
        print(name,seed,'global GDP/CPI',np.round(G,1),len(w),round(float(ess(w)),1),'CPI',c('median',5),c('lo68',5),c('hi68',5),'GDP',c('median',7),flush=True)
