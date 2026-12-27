# Per-spacing-bin reliability and ceiling, on the SAME analysis set as the rest
# of the paper (full COMPASS table, depth >=10 in all ten replicates).
import numpy as np, pandas as pd, sys
from scipy.special import logit
from scipy.stats import t as tdist
P=sys.argv[1] if len(sys.argv)>1 else '1e-2_ALL_WITH_WT.csv.gz'; LINES=['HEK','HeLa','K562','MCF7','HMC3']; REPS=[1,2]
cols=['Reference','wt_reference','snp','seq_type','gene_exon']
for L in LINES:
    for r in REPS: cols+=[f'{L}_rep{r}_included',f'{L}_rep{r}_excluded']
d=pd.read_csv(P,usecols=cols,low_memory=False).set_index('Reference')
sg=d[d.seq_type=='single']; key={(w,s):i for i,(w,s) in zip(sg.index,zip(sg.wt_reference,sg.snp))}
db=d[d.seq_type=='double']; rows=[]
for i,(w,s) in zip(db.index,zip(db.wt_reference,db.snp)):
    a,b=[x.strip() for x in s.split(';')]
    ia,ib=key.get((w,a)),key.get((w,b))
    if ia is not None and ib is not None:
        rows.append((w,ia,ib,i,abs(int(a.split(':')[0])-int(b.split(':')[0]))))
q=np.array(rows); pos={r:k for k,r in enumerate(d.index)}; idx=np.vectorize(pos.get)(q[:,:4]); gap=q[:,4]
Lg={};Tt={}
for L in LINES:
    for r in REPS:
        inc=np.nan_to_num(d[f'{L}_rep{r}_included'].to_numpy(float))
        exc=np.nan_to_num(d[f'{L}_rep{r}_excluded'].to_numpy(float)); tot=inc+exc
        Lg[(L,r)]=logit(np.clip(np.divide(inc,np.maximum(tot,1)),.01,.99)); Tt[(L,r)]=tot
us=np.ones(len(q),bool)
for L in LINES:
    for r in REPS: us &= (Tt[(L,r)][idx]>=10).all(1)
gi,gl=pd.factorize(d.gene_exon.to_numpy()[idx[:,0]][us]); NG=len(gl); crit=tdist.ppf(.975,NG-1)
G=gap[us]
def inter(L,r):
    v=Lg[(L,r)]; return (v[idx[:,3]]-(v[idx[:,1]]+v[idx[:,2]]-v[idx[:,0]]))[us]
sb=lambda r:2*r/(1+r)
edges=np.unique(np.quantile(G,np.linspace(0,1,7))); lab=np.digitize(G,edges[1:-1])
out=[]
for bi in sorted(set(lab)):
    s=lab==bi
    if s.sum()<200: continue
    def stat(mask):
        m=s&mask
        r1=np.mean([np.corrcoef(inter(L,1)[m],inter(L,2)[m])[0,1] for L in LINES])
        R=sb(r1)
        x=np.concatenate([(inter(L,1)[m]+inter(L,2)[m])/2 for L in LINES])
        dd=np.concatenate([(inter(L,1)[m]-inter(L,2)[m]) for L in LINES])
        vn=np.var(dd)/4
        return np.array([r1,R,np.sqrt(R),np.sqrt(max(np.var(x)-vn,0)),np.sqrt(vn)])
    f=stat(np.ones(len(gi),bool)); jk=np.stack([stat(gi!=i) for i in range(NG)])
    se=jk.std(0)*np.sqrt(NG-1)
    out.append(dict(gap_lo=int(G[s].min()),gap_hi=int(G[s].max()),pairs=int(s.sum()),
        rel_1rep=f[0],rel_2rep=f[1],ceiling=f[2],ceiling_se=se[2],
        sd_true=f[3],sd_noise=f[4]))
C=pd.DataFrame(out); C.to_csv('ceilings.csv',index=False)
pd.set_option('display.width',200,'display.float_format',lambda v:f'{v:.3f}')
print(f'full COMPASS table, depth>=10 all ten replicates: {us.sum()} pairs, {NG} exon groups\n')
print(C.to_string(index=False))
