import sys,numpy as np; sys.path.insert(0,'tests')
import conftest as c, inspect
from boe_var.analysis import irf,SHOCK_NAMES
import conftest
MP=SHOCK_NAMES.index("UK mon. pol.")
for s in range(1,33):
    c.SAMPLE_SEED,c.IDENT_SEED=s,s+1; m=c._build_identified(compute_weights=False,n_draws=40_000)
    R=np.stack([irf(d,B,21)[:,MP,:] for d,B in m.pairs])
    br,cpi,w,g=R[:,3],R[:,5],np.abs(R[:,0,8]),R[:,7]
    print(s,len(R),*(round(float(x),3) for x in((br[:,20]<br[:,0]).mean(),(br[:,20]>0).mean(),(cpi[:,12]<cpi[:,0]).mean(),(w<np.abs(g[:,8])).mean(),(np.argmin(g[:,:13],axis=1)>0).mean())),flush=True)
