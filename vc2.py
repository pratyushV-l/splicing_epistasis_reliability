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
NMS=np.array(['both intron1','both intron2','spans exon','both exonic','exon+intron1','exon+intron2'])
code=np.select([(lo_==0)&(hi_==0),(lo_==2)&(hi_==2),(lo_==0)&(hi_==2),(lo_==1)&(hi_==1),
                (lo_==0)&(hi_==1),(lo_==1)&(hi_==2)],[0,1,2,3,4,5],default=-1)
arch=NMS[code]
dep=np.minimum.reduce([n[wt],n[a],n[b],n[ab]])
L=logit(np.clip(inc/np.maximum(1,n),.01,.99))
gam_all=L[ab]-(L[a]+L[b]-L[wt]); main_all=(L[a]-L[wt])+(L[b]-L[wt])
MIN=10
ok=(dep>=MIN).all(2).all(1)
gi,gl=pd.factorize(gene[ok]); NG=len(gl); crit=tdist.ppf(.975,NG-1)
A=arch[ok]
gam=gam_all[ok]; mainsum=main_all[ok]

def decomp(x,mask):
    """x: (pairs,5,2). Returns (line-specific %, shared SD, line-spec SD)."""
    z=x[mask]; g=z.mean(2); J=g.shape[1]
    s2=np.var(z[:,:,0]-z[:,:,1])/2; vm=s2/2
    B=g.mean(1); W=((g-B[:,None])**2).sum(1)/(J-1)
    va=max(W.mean()-vm,0); vu=max(np.var(B)-(va+vm)/J,0)
    return (100*va/(va+vu) if va+vu>0 else np.nan), np.sqrt(vu), np.sqrt(va)

def jack(x,sub):
    f=lambda mk: decomp(x,sub&mk)[0]
    full=f(np.ones(len(gi),bool))
    jk=np.array([f(gi!=i) for i in range(NG)])
    return full, jk.std()*np.sqrt(NG-1)

print(f'depth>={MIN}, all 5 lines: {ok.sum()} pairs, {NG} genes\n')
print('PERCENT OF TRUE INTERACTION VARIANCE THAT IS CELL-LINE-SPECIFIC, by architecture')
print(f'{"class":16s} {"pairs":>6} {"interaction":>22} {"main effects":>20}')
rows=[]
for c in NMS:
    sub=(A==c)
    if sub.sum()<250: continue
    vi,si=jack(gam,sub); vm_,sm=jack(mainsum,sub)
    rows.append(dict(cls=c,pairs=int(sub.sum()),inter=vi,inter_se=si,main=vm_,main_se=sm))
    print(f'{c:16s} {sub.sum():6d}   {vi:6.1f}% ({vi-crit*si:4.1f}-{vi+crit*si:4.1f})   '
          f'{vm_:6.1f}% ({vm_-crit*sm:4.1f}-{vm_+crit*sm:4.1f})')
R=pd.DataFrame(rows)
# contrast: within-exon regulatory pairs vs exon-flanking (core spliceosome) pairs
sub_loc=(A=='both exonic'); sub_def=(A=='spans exon')
f=lambda mk: decomp(gam,sub_loc&mk)[0]-decomp(gam,sub_def&mk)[0]
v=f(np.ones(len(gi),bool)); jk=np.array([f(gi!=i) for i in range(NG)]); se=jk.std()*np.sqrt(NG-1)
print(f'\ncontrast  both exonic  minus  spans exon : {v:+.1f} pp  SE {se:.1f}  '
      f'p={2*tdist.sf(abs(v/se),NG-1):.3g}')
R.to_csv('out/variance_components.csv',index=False)

# Is line-specific epistasis just downstream of line-specific main effects?
# Use replicate 0 for one term and replicate 1 for the other so their noise is independent.
print('\nIS LINE-SPECIFIC EPISTASIS DOWNSTREAM OF LINE-SPECIFIC MAIN EFFECTS?')
def alpha(x,t):
    g=x[:,:,t]; return g-g.mean(1,keepdims=True)
for t1,t2,lab in [(0,1,'int rep0 vs main rep1'),(1,0,'int rep1 vs main rep0')]:
    ai=alpha(gam,t1).ravel(); am=alpha(mainsum,t2).ravel()
    print(f'  {lab}: r = {np.corrcoef(ai,am)[0,1]:+.4f}  (n={len(ai)})')
ai0,ai1=alpha(gam,0).ravel(),alpha(gam,1).ravel()
print(f'  interaction rep0 vs rep1 (its own reproducible line-specific signal): '
      f'r = {np.corrcoef(ai0,ai1)[0,1]:+.4f}')
am0,am1=alpha(mainsum,0).ravel(),alpha(mainsum,1).ravel()
print(f'  main effects rep0 vs rep1: r = {np.corrcoef(am0,am1)[0,1]:+.4f}')
