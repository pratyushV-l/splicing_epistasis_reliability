# The standing alternative for FAS specifically: Baeza-Centurion showed apparent
# epistasis in this exact exon is largely a nonlinear scaling from splicing strength
# to inclusion. If SF3B1 knockdown just moves variants along that curve, interactions
# would appear to diverge more than main effects for purely mechanical reasons.
# Control: stratify by main-effect magnitude and by where the double sits on the curve.
import numpy as np, pandas as pd, itertools
from scipy.stats import t as tdist
d=pd.read_excel('/mnt/user-data/uploads/2168cc8f-GSE111316_Processed_Data_File_02.xlsx')
w=d.index[d['Number.Mutations']==0].item(); ref=d.Sequence[w]
K=[tuple((i,b) for i,b in enumerate(s) if b!=ref[i]) for s in d.Sequence]
ix={v:i for i,v in enumerate(K)}
sel=[k for k in K if len(k)==2 and k[:1] in ix and k[1:] in ix]
q=np.array([[w,ix[k[:1]],ix[k[1:]],ix[k]] for k in sel]); posn=np.array([[k[0][0],k[1][0]] for k in sel])
L=np.log(d.iloc[:,[3,4,5,9,10,11]].to_numpy(float)).reshape(-1,2,3)
wt,a,b,ab=q.T
M=L.mean((1,2))                                   # grand mean log ES per variant
absmain=np.abs(M[a]-M[wt])+np.abs(M[b]-M[wt])     # summed main-effect magnitude
addpred=M[a]+M[b]-M[wt]                            # additive prediction: position on the curve
psi=d.iloc[:,[8,14]].values                        # summary PSI, both conditions
bounded=((psi[q]>=0)&(psi[q]<=100)).all((1,2))
T=lambda nm,c,r:(lambda v:{'single':v[a]-v[wt],'interaction':v[ab]-(v[a]+v[b]-v[wt])}[nm])(L[:,c,r])
WI=[(c,i,j) for c in (0,1) for i,j in itertools.combinations(range(3),2)]
BE=[(i,j) for i in range(3) for j in range(3)]
POS=sorted(set(posn.ravel()))
def run(sub,label):
    masks=[((posn!=p).all(1))&sub for p in POS]
    masks=[m for m in masks if m.sum()>200]
    if sub.sum()<400 or len(masks)<10: return
    def stat(mask):
        v={}
        for nm in ('single','interaction'):
            rw=np.mean([np.corrcoef(T(nm,c,i)[mask],T(nm,c,j)[mask])[0,1] for c,i,j in WI])
            rb=np.mean([np.corrcoef(T(nm,0,i)[mask],T(nm,1,j)[mask])[0,1] for i,j in BE])
            v[nm]=100*(rw-rb)/rw
        return np.array([v['single'],v['interaction'],v['interaction']/v['single']])
    f=stat(sub); jk=np.stack([stat(m) for m in masks])
    se=jk.std(0)*np.sqrt(len(masks)-1); cr=tdist.ppf(.975,len(masks)-1)
    print(f'{label:34s} {sub.sum():6d} {f[0]:7.2f} {f[1]:9.2f} '
          f'{f[2]:8.2f}x [{f[2]-cr*se[2]:5.2f},{f[2]+cr*se[2]:5.2f}]')
    ROWS.append(dict(stratum=label,pairs=int(sub.sum()),main=f[0],inter=f[1],ratio=f[2],
                     lo=f[2]-cr*se[2],hi=f[2]+cr*se[2]))
ROWS=[]
print(f'{"stratum":34s} {"pairs":>6} {"main%":>7} {"inter%":>9} {"ratio":>22}')
run(np.ones(len(q),bool),'all pairs')
Qm=pd.qcut(absmain,4,labels=False)
for k in range(4): run(Qm==k,f'main-effect magnitude quartile {k+1}')
Qa=pd.qcut(addpred,4,labels=False)
for k in range(4): run(Qa==k,f'additive prediction quartile {k+1}')
run(bounded,'summary PSI within 0-100')

import pandas as _p; _p.DataFrame(ROWS).to_csv('out/fas_strata.csv',index=False)
