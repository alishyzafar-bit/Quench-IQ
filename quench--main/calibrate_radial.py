import pandas as pd,numpy as np,sys,time; 
from multiprocessing import Pool
import metallurgy_solver_1d as m, thermal_solver_1d as t
from scipy.optimize import differential_evolution
D=pd.read_csv('validation_data/radial_bar_expanded_24pts.csv').to_dict('records')
def one(a):
    x,r,n=a
    m.HARDENABILITY_EXPONENT,fp,b,hw,ho=x; m.FP_TIME_SCALE=10**fp; m.BAINITE_TIME_SCALE=10**b; t.H_SCALE.update(water=10**hw,oil=10**ho)
    c={e:r[e+'_wt'] for e in ('C','Mn','Si','Ni','Cr','Mo')}; tt=min(3600,t.recommended_sim_time(r['bar_diameter_mm'],r['quenchant'])*1.5)
    *_,tm,_,T,ph=m.run_coupled_quench_simulation(r['bar_diameter_mm']/2000,845,30,30,r['quenchant'],1.0,c,tt,dt=tt/n,n_nodes=21)
    return m.predict_radial_hardness(tm,T,ph,c)[0 if r['radial_pos']=='center_r0' else 10]
def stats(x,split,n=1500):
    R=[r for r in D if r['split']==split]; e=np.array([one((x,r,n))-r['target_hrc'] for r in R]); ins=sum(r['min_hrc']<=r['target_hrc']+v<=r['max_hrc'] for r,v in zip(R,e))
    return round(float(abs(e).mean()),2),round(float(np.sqrt((e**2).mean())),2),round(float(abs(e).max()),1),int(ins),np.round(e,1).tolist()
TR=[r for r in D if r['split']=='train']
def loss(x):
    e=[]
    for r in TR:
        d=one((x,r,500))-r['target_hrc']; half=(r['max_hrc']-r['min_hrc'])/2
        e.append(abs(d)+2*max(0,abs(d)-half+0.5))
    return float(np.mean(e))
if __name__=='__main__':
    res=differential_evolution(loss,[(0,2.5),(-1.5,1.5),(-1.5,1.5),(-.7,.5),(-.5,.5)],popsize=8,maxiter=int(sys.argv[1]),seed=1,polish=False,workers=int(sys.argv[2]),updating='deferred')
    print('x',np.round(res.x,3).tolist(),res.fun); print('train',stats(res.x,'train'))
