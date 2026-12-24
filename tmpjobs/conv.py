import sys,time,logging; sys.path[:0]=['src','tests']; logging.disable(50)
import numpy as np,conftest as c
from boe_var import analysis
n,s0,k=map(int,sys.argv[1:4])
if len(sys.argv)>4:
    import boe_var.data as D; f=D.load_data; D.load_data=lambda:f(sys.argv[4])
for s in range(s0,s0+k):
    t=time.time(); c.SAMPLE_SEED=s; c.IDENT_SEED=s+1; I=c._build_identified(True,n)
    m=analysis.fevd_bands(I.pairs,horizons=4,weights=I.weights)['median'][:,:,3]; m=m/m.sum(1,keepdims=True)
    g=analysis.fevd_group_shares(I.pairs,{'g':[0,1,2]},quarters_ahead=4,weights=I.weights)['g']
    print(n,s,len(I.pairs),round(1/(I.weights**2).sum(),1),*[round(float(m[i,:3].sum()),4) for i in(7,5)],'mean',*[round(float(g['mean'][i]),4) for i in(7,5)],round(time.time()-t,1),flush=True)
