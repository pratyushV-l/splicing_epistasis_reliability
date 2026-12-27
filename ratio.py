# The invariant: how much more of its reproducible signal does the interaction term
# lose when crossing context, relative to a main effect? Tested in two assays.
import numpy as np, pandas as pd, itertools, sys
from scipy.stats import t as tdist
from scipy.special import logit

out=[]
# ---------- FAS exon 6: context = SF3B1 knockdown, 3 reps per condition ----------
d=pd.read_excel('/mnt/user-data/uploads/2168cc8f-GSE111316_Processed_Data_File_02.xlsx')
w=d.index[d['Number.Mutations']==0].item(); ref=d.Sequence[w]
K=[tuple((i,b) for i,b in enumerate(s) if b!=ref[i]) for s in d.Sequence]
ix={v:i for i,v in enumerate(K)}
sel=[k for k in K if len(k)==2 and k[:1] in ix and k[1:] in ix]
q=np.array([[w,ix[k[:1]],ix[k[1:]],ix[k]] for k in sel]); posn=np.array([[k[0][0],k[1][0]] for k in sel])
L=np.log(d.iloc[:,[3,4,5,9,10,11]].to_numpy(float)).reshape(-1,2,3)
wt,a,b,ab=q.T
T=lambda nm,c,r:(lambda v:{'single':v[a]-v[wt],'interaction':v[ab]-(v[a]+v[b]-v[wt])}[nm])(L[:,c,r])
WI=[(c,i,j) for c in (0,1) for i,j in itertools.combinations(range(3),2)]
BE=[(i,j) for i in range(3) for j in range(3)]
POS=sorted(set(posn.ravel())); masks=[(posn!=p).all(1) for p in POS]
def fas_stat(mask):
    v={}
    for nm in ('single','interaction'):
        rw=np.mean([np.corrcoef(T(nm,c,i)[mask],T(nm,c,j)[mask])[0,1] for c,i,j in WI])
        rb=np.mean([np.corrcoef(T(nm,0,i)[mask],T(nm,1,j)[mask])[0,1] for i,j in BE])
        v[nm]=100*(rw-rb)/rw
    return np.array([v['single'],v['interaction'],v['interaction']/v['single']])
f=fas_stat(np.ones(len(q),bool)); jk=np.stack([fas_stat(m) for m in masks])
se=jk.std(0)*np.sqrt(len(POS)-1); cr=tdist.ppf(.975,len(POS)-1)
out.append(('FAS exon 6','SF3B1 knockdown',len(q),len(POS),f,se,cr))

# ---------- COMPASS: context = 5 cell lines, 2 reps per line ----------
P=sys.argv[1] if len(sys.argv)>1 else '1e-2_ALL_WITH_WT.csv.gz'
LINES=['HEK','HeLa','K562','MCF7','HMC3']; REPS=[1,2]
cols=['Reference','wt_reference','snp','seq_type','gene_exon']
for Ln in LINES:
    for r in REPS: cols+=[f'{Ln}_rep{r}_included',f'{Ln}_rep{r}_excluded']
D=pd.read_csv(P,usecols=cols,low_memory=False).set_index('Reference')
sg=D[D.seq_type=='single']; key={(x,s):i for i,(x,s) in zip(sg.index,zip(sg.wt_reference,sg.snp))}
db=D[D.seq_type=='double']; rows=[]
for i,(x,s) in zip(db.index,zip(db.wt_reference,db.snp)):
    p,r_=[t.strip() for t in s.split(';')]
    ia,ib=key.get((x,p)),key.get((x,r_))
    if ia is not None and ib is not None: rows.append((x,ia,ib,i))
qq=np.array(rows); pos={r:k for k,r in enumerate(D.index)}; idx=np.vectorize(pos.get)(qq)
Lg={};Tt={}
for Ln in LINES:
    for r in REPS:
        inc=np.nan_to_num(D[f'{Ln}_rep{r}_included'].to_numpy(float))
        exc=np.nan_to_num(D[f'{Ln}_rep{r}_excluded'].to_numpy(float)); tot=inc+exc
        Lg[(Ln,r)]=logit(np.clip(np.divide(inc,np.maximum(tot,1)),.01,.99)); Tt[(Ln,r)]=tot
us=np.ones(len(qq),bool)
for Ln in LINES:
    for r in REPS: us &= (Tt[(Ln,r)][idx]>=10).all(1)
gi,gl=pd.factorize(D.gene_exon.to_numpy()[idx[:,0]][us]); NG=len(gl)
TC=lambda nm,Ln,r:(lambda v:{'single':v[idx[:,1]]-v[idx[:,0]],
    'interaction':v[idx[:,3]]-(v[idx[:,1]]+v[idx[:,2]]-v[idx[:,0]])}[nm][us])(Lg[(Ln,r)])
def cp_stat(mask):
    v={}
    for nm in ('single','interaction'):
        rw=np.mean([np.corrcoef(TC(nm,Ln,1)[mask],TC(nm,Ln,2)[mask])[0,1] for Ln in LINES])
        rb=np.mean([np.corrcoef(TC(nm,A,ra)[mask],TC(nm,B,rb_)[mask])[0,1]
                    for i,A in enumerate(LINES) for B in LINES[i+1:] for ra in REPS for rb_ in REPS])
        v[nm]=100*(rw-rb)/rw
    return np.array([v['single'],v['interaction'],v['interaction']/v['single']])
f2=cp_stat(np.ones(len(gi),bool)); jk2=np.stack([cp_stat(gi!=i) for i in range(NG)])
se2=jk2.std(0)*np.sqrt(NG-1); cr2=tdist.ppf(.975,NG-1)
out.append(('COMPASS','5 cell lines',int(us.sum()),NG,f2,se2,cr2))

print(f'{"assay":12s} {"context":18s} {"pairs":>7} {"units":>6} '
      f'{"main % lost":>13} {"interaction % lost":>20} {"ratio":>20}')
rec=[]
for nm,ctx,n,u,f,se,cr in out:
    print(f'{nm:12s} {ctx:18s} {n:7d} {u:6d} '
          f'{f[0]:7.2f} +-{cr*se[0]:4.2f} {f[1]:13.2f} +-{cr*se[1]:4.2f} '
          f'{f[2]:9.2f}x [{f[2]-cr*se[2]:.2f},{f[2]+cr*se[2]:.2f}]')
    rec.append(dict(assay=nm,context=ctx,pairs=n,units=u,main_pct=f[0],main_se=se[0],
        inter_pct=f[1],inter_se=se[1],ratio=f[2],ratio_se=se[2],
        ratio_lo=f[2]-cr*se[2],ratio_hi=f[2]+cr*se[2],
        p_ratio_gt1=tdist.sf((f[2]-1)/se[2],u-1)))
R=pd.DataFrame(rec); R.to_csv('ratio_two_assays.csv',index=False)
print('\none-sided p that the ratio exceeds 1:')
for _,x in R.iterrows(): print(f'  {x.assay:12s} {x.p_ratio_gt1:.3g}')
