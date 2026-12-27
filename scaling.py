# Does the junction gradient survive the scaling-law explanation?
# Single-variant effects are larger near splice sites (established). A sigmoidal
# efficiency->inclusion map turns larger main effects into larger APPARENT epistasis.
# So: condition on main-effect magnitude and on WT inclusion, and see what is left.
import numpy as np, pandas as pd
from scipy.special import logit
from scipy.stats import t as tdist
U='/mnt/user-data/uploads/'
G=np.load(U+'c7a48043-graph.npz'); q=G['q']; n=G['n']; gene=G['gene']
inc=np.load(U+'6ed707bd-inc.npy'); m=pd.read_csv(U+'8b2ad2da-metadata.csv.gz')
wt,a,b,ab=q.T
P=[m.snp.iloc[k].str.strip().str.split(':').str[0].astype(int).to_numpy() for k in (a,b)]
st=m.intron1.iloc[wt].str.len().values; en=st+m.exon.iloc[wt].str.len().values
reg=[np.where(p<st,0,np.where(p<en,1,2)) for p in P]
lo_,hi_=np.minimum(*reg),np.maximum(*reg)
NM=np.array(['both intron1','both intron2','spans exon','both exonic','exon+intron1','exon+intron2'])
code=np.select([(lo_==0)&(hi_==0),(lo_==2)&(hi_==2),(lo_==0)&(hi_==2),(lo_==1)&(hi_==1),
                (lo_==0)&(hi_==1),(lo_==1)&(hi_==2)],[0,1,2,3,4,5],default=-1)
arch=NM[code]
dj=[np.minimum(np.abs(p-st),np.abs(p-en)) for p in P]
dep=np.minimum.reduce([n[wt],n[a],n[b],n[ab]])
L=logit(np.clip(inc/np.maximum(1,n),.01,.99))
g=L[ab]-(L[a]+L[b]-L[wt]); ok=(dep>=30).all(2)
u=np.where(ok,g.mean(2)**2-(g[:,:,0]-g[:,:,1])**2/4,np.nan); keep=ok.sum(1)>=3
nan=lambda X: np.nanmean(np.where(ok,X,np.nan),1)
sA=L[a]-L[wt]; sB=L[b]-L[wt]
d=pd.DataFrame(dict(gene=gene,arch=arch,lg=np.log2(np.abs(P[0]-P[1])),
    ljmin=np.log2(np.minimum(*dj)+1), ljmax=np.log2(np.maximum(*dj)+1),
    u=nan(u if u.ndim==2 else u),
    absadd=nan(np.abs((sA+sB).mean(2))),                 # |additive prediction|
    sev=nan((np.abs(sA)+np.abs(sB)).mean(2)),            # summed main-effect magnitude
    wtlog=nan(np.abs(L[wt].mean(2))) ))[keep].copy()      # |logit WT inclusion|
gi,gl=pd.factorize(d.gene.values); NG=len(gl); crit=tdist.ppf(.975,NG-1)
def jk(f):
    full=f(np.ones(len(gi),bool)); J=np.stack([f(gi!=i) for i in range(NG)])
    return full,J.std(0)*np.sqrt(NG-1)
D=pd.get_dummies(d.arch,dtype=float).drop(columns=['both intron1']); cols=list(D.columns)
one=np.ones(len(d)); y=d.u.values
blocks={
 'geometry only'              : [d.lg,D,d.ljmin,d.ljmax],
 '+ main-effect magnitude'    : [d.lg,D,d.ljmin,d.ljmax,d.sev,d.sev**2],
 '+ magnitude + WT inclusion' : [d.lg,D,d.ljmin,d.ljmax,d.sev,d.sev**2,d.absadd,d.absadd**2,d.wtlog],
}
ROWS=[]
print(f'{len(d)} pairs, {NG} genes\n')
for nm,bs in blocks.items():
    parts=[one]+[ (x.values if hasattr(x,"values") else x) for x in bs ]
    X=np.column_stack([p if p.ndim>1 else p.reshape(-1,1) for p in parts])
    i_lg=1; i_span=2+cols.index('spans exon'); i_jmax=2+len(cols)+1
    out=[]
    for lab,i in [('spacing',i_lg),('junction, far site',i_jmax),('spans exon',i_span)]:
        v,se=jk(lambda mk,i=i: np.linalg.lstsq(X[mk],y[mk],rcond=None)[0][i])
        out.append(f'{lab} {v:+.4f} (p={2*tdist.sf(abs(v/se),NG-1):.1e})')
        ROWS.append(dict(model=nm,term=lab,estimate=v,se=se,lo=v-crit*se,hi=v+crit*se,
                         p=2*tdist.sf(abs(v/se),NG-1)))
    print(f'  {nm:28s} ' + ' | '.join(out))
pd.DataFrame(ROWS).to_csv('conditioning.csv',index=False)
# is main-effect magnitude itself larger near junctions?
print()
d['jb']=pd.qcut(d.ljmax,5,labels=False,duplicates='drop')
print('  mean summed main-effect magnitude by junction-distance quintile:')
print('   ', np.round(d.groupby('jb').sev.mean().values,3), ' (near -> far)')
