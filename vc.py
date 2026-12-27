# Two-way random-effects decomposition of the interaction term.
#   gamma_ijt = mu_i + alpha_ij + eps_ijt
#     mu_i    pair's interaction shared across cell lines
#     alpha_ij cell-line-specific deviation for that pair
#     eps     measurement noise (estimated from the replicate axis)
# Nobody can do this without BOTH replicates and multiple cell types.
import numpy as np, pandas as pd
from scipy.special import logit
U='/mnt/user-data/uploads/'
G=np.load(U+'c7a48043-graph.npz'); q=G['q']; n=G['n']; gene=G['gene']
inc=np.load(U+'6ed707bd-inc.npy'); m=pd.read_csv(U+'8b2ad2da-metadata.csv.gz')
wt,a,b,ab=q.T
dep=np.minimum.reduce([n[wt],n[a],n[b],n[ab]])
L=logit(np.clip(inc/np.maximum(1,n),.01,.99))
terms={'single A':L[a]-L[wt],'single B':L[b]-L[wt],'double AB':L[ab]-L[wt],
       'interaction':L[ab]-(L[a]+L[b]-L[wt])}
for MIN in (10,20,30):
    ok=(dep>=MIN).all(2).all(1)          # BALANCED: all 5 lines usable
    print(f'\n=== depth>={MIN} in all 5 lines, both replicates: {ok.sum()} pairs, '
          f'{len(set(gene[ok]))} genes ===')
    print(f'{"term":12s} {"noise SD":>9} {"shared SD":>10} {"line-spec SD":>13} '
          f'{"% var line-specific":>20}')
    for nm,X in terms.items():
        x=X[ok]                                   # (pairs, 5, 2)
        g=x.mean(2)                               # (pairs, 5) replicate mean
        s2_eps=np.var(x[:,:,0]-x[:,:,1])/2        # per-replicate noise variance
        v_mean=s2_eps/2                           # noise variance of a 2-rep mean
        B=g.mean(1)
        W=((g-B[:,None])**2).sum(1)/(g.shape[1]-1)
        v_alpha=max(W.mean()-v_mean,0)
        v_mu=max(np.var(B)-(v_alpha+v_mean)/g.shape[1],0)
        frac=100*v_alpha/(v_alpha+v_mu) if (v_alpha+v_mu)>0 else np.nan
        print(f'{nm:12s} {np.sqrt(s2_eps):9.3f} {np.sqrt(v_mu):10.3f} '
              f'{np.sqrt(v_alpha):13.3f} {frac:19.1f}%')
