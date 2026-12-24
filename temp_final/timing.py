import time, sys
t0=time.time()
from policyengine_macro import core
t1=time.time(); r=core.svar_forecast(12); t2=time.time()
import boe_var
print(boe_var.__file__, 'import %.1f'%(t1-t0),'call %.1f s'%(t2-t1), r['accepted_draws'], r['ess'], r['warnings'])
for k in('cpi_inflation_yoy','gdp_growth_yoy'): print(k,[(q['quarter'],q['median'],q['lo68'],q['hi68']) for q in r[k]][::4])
