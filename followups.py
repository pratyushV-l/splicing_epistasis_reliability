# Follow-ups to reliability.py:
#   (4) does the within-class spacing slope survive a junction-distance covariate?
#   (5) split-half stability of the three findings over genes
#   (6) is the downstream-intron class really different, or is its short intron the cause?
import numpy as np, pandas as pd
from scipy.special import logit
from scipy.stats import t as tdist
U = '/mnt/user-data/uploads/'
G = np.load(U + 'c7a48043-graph.npz'); q = G['q']; n = G['n']; gene = G['gene']
inc = np.load(U + '6ed707bd-inc.npy'); m = pd.read_csv(U + '8b2ad2da-metadata.csv.gz')
wt, a, b, ab = q.T
P = [m.snp.iloc[k].str.strip().str.split(':').str[0].astype(int).to_numpy() for k in (a, b)]
st = m.intron1.iloc[wt].str.len().values
en = st + m.exon.iloc[wt].str.len().values
reg = [np.where(p < st, 0, np.where(p < en, 1, 2)) for p in P]
lo_, hi_ = np.minimum(*reg), np.maximum(*reg)
NAMES = np.array(['both intron1', 'both intron2', 'spans exon', 'both exonic',
                  'exon+intron1', 'exon+intron2'])
code = np.select([(lo_ == 0) & (hi_ == 0), (lo_ == 2) & (hi_ == 2), (lo_ == 0) & (hi_ == 2),
                  (lo_ == 1) & (hi_ == 1), (lo_ == 0) & (hi_ == 1), (lo_ == 1) & (hi_ == 2)],
                 [0, 1, 2, 3, 4, 5], default=-1)
arch = NAMES[code]; gapnt = np.abs(P[0] - P[1]); lg = np.log2(gapnt)

# distance from each site to the nearer splice junction, and the pair's minimum / maximum
dj   = [np.minimum(np.abs(p - st), np.abs(p - en)) for p in P]
jmin = np.minimum(*dj)                 # closer site's junction distance
jmax = np.maximum(*dj)
intron2_len = (m.intron2.str.len().values)[wt]

dep = np.minimum.reduce([n[wt], n[a], n[b], n[ab]])
MIN, CLIP = 30, .01
L = logit(np.clip(inc / np.maximum(1, n), CLIP, 1 - CLIP))
g = L[ab] - (L[a] + L[b] - L[wt]); ok = (dep >= MIN).all(2)
u = np.where(ok, g.mean(2) ** 2 - (g[:, :, 0] - g[:, :, 1]) ** 2 / 4, np.nan)
keep = ok.sum(1) >= 3
d = pd.DataFrame(dict(gene=gene, arch=arch, lg=lg, gapnt=gapnt, jmin=jmin, jmax=jmax,
                      i2len=intron2_len, u=np.nanmean(np.where(ok, u, np.nan), 1)))[keep].copy()
d['ljmin'] = np.log2(d.jmin + 1); d['ljmax'] = np.log2(d.jmax + 1)
gi, gl = pd.factorize(d.gene.values); NG = len(gl); crit = tdist.ppf(.975, NG - 1)

def jack(f, idx=None, gidx=gi, N=NG):
    full = f(np.ones(len(gidx), bool))
    jk = np.stack([f(gidx != i) for i in range(N)])
    return full, jk.std(0) * np.sqrt(N - 1)

def beta(X, y, which):
    return lambda mk: np.linalg.lstsq(X[mk], y[mk], rcond=None)[0][which]

print('=' * 92); print('(4) does the within-class spacing slope survive junction distance?'); print('=' * 92)
Dg = pd.get_dummies(d.arch, drop_first=True, dtype=float).values
y = d.u.values; one = np.ones(len(d))
specs = {
 'spacing alone':                      np.column_stack([one, d.lg]),
 '+ architecture':                     np.column_stack([one, d.lg, Dg]),
 '+ architecture + junction (closer)': np.column_stack([one, d.lg, Dg, d.ljmin]),
 '+ architecture + both junctions':    np.column_stack([one, d.lg, Dg, d.ljmin, d.ljmax]),
}
for nm, X in specs.items():
    v, se = jack(beta(X, y, 1))
    print(f'  beta(log2 spacing) {nm:36s} {v:+.4f}  SE {se:.4f}  '
          f'CI [{v-crit*se:+.4f},{v+crit*se:+.4f}]  p={2*tdist.sf(abs(v/se),NG-1):.3g}')
X = specs['+ architecture + both junctions']
for j, nm in [(X.shape[1] - 2, 'closer site'), (X.shape[1] - 1, 'farther site')]:
    v, se = jack(beta(X, y, j))
    print(f'  beta(log2 junction distance, {nm:12s})      {v:+.4f}  SE {se:.4f}  '
          f'p={2*tdist.sf(abs(v/se),NG-1):.3g}')

print(); print('=' * 92)
print('(6) exon+intron2 vs exon+intron1: donor-site effect, or the short downstream intron?')
print('=' * 92)
print(f'  downstream intron length: median {np.median(d.i2len):.0f} nt, '
      f'90th pct {np.percentile(d.i2len,90):.0f}')
for lim in (None, 20, 30):
    s1 = (d.arch == 'exon+intron1').values; s2 = (d.arch == 'exon+intron2').values
    if lim:                                   # match on how far the intronic site reaches
        s1 = s1 & (d.jmax <= lim).values; s2 = s2 & (d.jmax <= lim).values
    tag = 'all pairs' if lim is None else f'intronic site within {lim} nt of its junction'
    out = []
    for nm, s in [('exon+intron1', s1), ('exon+intron2', s2)]:
        if s.sum() < 60: out.append((nm, s.sum(), np.nan, np.nan)); continue
        v, se = jack(lambda mk: np.sqrt(max(d.u.values[s & mk].mean(), 0)))
        out.append((nm, s.sum(), v, se))
    print(f'  {tag}:')
    for nm, cnt, v, se in out:
        txt = 'too few pairs' if np.isnan(v) else f'SD {v:.3f} ({v-crit*se:.3f}-{v+crit*se:.3f})'
        print(f'     {nm:14s} n={cnt:5d}  {txt}')

print(); print('=' * 92); print('(5) split-half stability over genes (NOT confirmatory: all genes already explored)')
print('=' * 92)
rng = np.random.default_rng(11)
genes = np.array(gl); res = []
for rep in range(200):
    half = set(rng.permutation(genes)[:len(genes) // 2])
    mk = np.array([x in half for x in d.gene.values])
    for name, mask in [('A', mk), ('B', ~mk)]:
        Xb = np.column_stack([np.ones(mask.sum()), d.lg.values[mask],
                              pd.get_dummies(d.arch[mask], drop_first=True, dtype=float).values])
        bw = np.linalg.lstsq(Xb, y[mask], rcond=None)[0][1]
        Xa = np.column_stack([np.ones(mask.sum()), d.lg.values[mask]])
        ba = np.linalg.lstsq(Xa, y[mask], rcond=None)[0][1]
        sp = np.sqrt(max(d.u.values[mask & (d.arch == 'spans exon').values].mean(), 0))
        i1 = np.sqrt(max(d.u.values[mask & (d.arch == 'both intron1').values].mean(), 0))
        res.append(dict(rep=rep, half=name, beta_alone=ba, beta_within=bw,
                        sd_spans=sp, sd_intron1=i1, contrast=sp - i1))
R = pd.DataFrame(res)
for k, lab in [('beta_alone', 'spacing slope, no architecture'),
               ('beta_within', 'spacing slope, within architecture'),
               ('contrast', 'SD(spans exon) - SD(both intron1)')]:
    v = R[k]
    sign = (v < 0).mean() if 'beta' in k else (v > 0).mean()
    print(f'  {lab:36s} median {v.median():+.4f}  '
          f'[{v.quantile(.05):+.4f},{v.quantile(.95):+.4f}]  expected sign in {100*sign:.0f}% of halves')
