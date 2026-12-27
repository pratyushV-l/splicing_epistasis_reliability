# FAS exon 6 replication of the matched-precision cross-context analysis.
# Context here is an siRNA perturbation (SF3B1 knockdown) rather than a cell type,
# and there are 3 replicates per condition, so within- and between-context
# correlations are again both measured at one replicate of noise per side.
import numpy as np, pandas as pd, itertools, sys
from scipy.stats import t as tdist
F=sys.argv[1] if len(sys.argv)>1 else '/mnt/user-data/uploads/2168cc8f-GSE111316_Processed_Data_File_02.xlsx'
d=pd.read_excel(F)
assert d.Sequence.is_unique
w=d.index[d['Number.Mutations']==0].item(); ref=d.Sequence[w]
def keyf(s):
    assert len(s)==len(ref)
    return tuple((i,b) for i,b in enumerate(s) if b!=ref[i])
K=list(map(keyf,d.Sequence)); assert np.array_equal(list(map(len,K)),d['Number.Mutations'])
ix={v:i for i,v in enumerate(K)}
q=np.array([[w,ix[k[:1]],ix[k[1:]],ix[k]] for k in K if len(k)==2 and k[:1] in ix and k[1:] in ix])
posn=np.array([[k[0][0],k[1][0]] for k in K if len(k)==2 and k[:1] in ix and k[1:] in ix])
print(f'FAS exon 6: {len(q)} complete WT/A/B/AB quartets, {len(ref)} nt, '
      f'{len(set(posn.ravel()))} mutated positions')
ES=d.iloc[:,[3,4,5,9,10,11]].to_numpy(float)
assert (ES>0).all() and np.isfinite(ES).all()
L=np.log(ES).reshape(-1,2,3)                        # (variants, condition, replicate)
wt,a,b,ab=q.T
def term(nm,c,r):
    v=L[:,c,r]
    return {'single':v[a]-v[wt],'double':v[ab]-v[wt],
            'interaction':v[ab]-(v[a]+v[b]-v[wt])}[nm]
# jackknife over mutated positions: dropping a position removes every pair touching it
POS=sorted(set(posn.ravel())); NP=len(POS); crit=tdist.ppf(.975,NP-1)
keep=[(posn!=p).all(1) for p in POS]
WITHIN=[(c,i,j) for c in (0,1) for i,j in itertools.combinations(range(3),2)]
BETWEEN=[(i,j) for i in range(3) for j in range(3)]
print(f'{len(WITHIN)} within-condition replicate pairs, {len(BETWEEN)} between-condition pairs\n')
print(f'{"term":12s} {"r_within":>9} {"r_between":>10} {"% lost":>8} {"rho_true":>9} '
      f'{"95% CI":>18} {"p":>10}')
rows=[]
for nm in ['single','double','interaction']:
    def stat(mask):
        rw=[np.corrcoef(term(nm,c,i)[mask],term(nm,c,j)[mask])[0,1] for c,i,j in WITHIN]
        rb=[np.corrcoef(term(nm,0,i)[mask],term(nm,1,j)[mask])[0,1] for i,j in BETWEEN]
        W,B=np.mean(rw),np.mean(rb); return np.array([W,B,100*(W-B)/W])
    f=stat(np.ones(len(q),bool))
    jk=np.stack([stat(k) for k in keep]); se=jk.std(0)*np.sqrt(NP-1)
    p=2*tdist.sf(abs(f[2]/se[2]),NP-1)
    print(f'{nm:12s} {f[0]:9.3f} {f[1]:10.3f} {f[2]:8.1f}% {1-f[2]/100:9.3f} '
          f' [{1-(f[2]+crit*se[2])/100:.3f},{1-(f[2]-crit*se[2])/100:.3f}] {p:10.2e}')
    rows.append(dict(assay='FAS exon 6',term=nm,pairs=len(q),positions=NP,
                     r_within=f[0],r_between=f[1],pct_lost=f[2],se=se[2],
                     rho_true=1-f[2]/100,p=p))
pd.DataFrame(rows).to_csv('out/fas_cross_context.csv',index=False)
# single-replicate reliability comparison against COMPASS
print(f'\nsingle-replicate reliability of each term (within-condition, FAS):')
for nm in ['single','double','interaction']:
    rw=np.mean([np.corrcoef(term(nm,c,i),term(nm,c,j))[0,1] for c,i,j in WITHIN])
    print(f'  {nm:12s} {rw:.3f}')
