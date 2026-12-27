# Reliability-corrected analysis of pairwise interaction transfer in COMPASS.
#
# Rationale. The interaction term g = L(AB) - [L(A)+L(B)-L(WT)] is a difference of
# four noisy logits, so its sampling variance is large and its reliability low.
# Any statistic computed on g -- including its correlation with the same pair measured
# in another cell line, and including a model's accuracy at predicting it -- is
# attenuated by that unreliability. If reliability itself varies with mutation
# spacing, an apparent spacing effect can be produced with no change in the
# underlying quantity. inc.npy carries two replicates per line, so reliability is
# measurable and the attenuation can be removed.
#
# Writes: reliability_by_spacing.csv, transfer_trend.csv, architecture.csv,
#         junction.csv, term_transfer.csv
import sys, numpy as np, pandas as pd
from scipy.special import logit
from scipy.stats import t as tdist

SRC  = sys.argv[1] if len(sys.argv) > 1 else '.'
MIN  = int(sys.argv[2]) if len(sys.argv) > 2 else 30     # min limiting depth, both replicates
CLIP = float(sys.argv[3]) if len(sys.argv) > 3 else .01
NBIN = 6

G    = np.load(f'{SRC}/graph.npz'); q = G['q']; n = G['n']; gene = G['gene']
inc  = np.load(f'{SRC}/inc.npy')
m    = pd.read_csv(f'{SRC}/metadata.csv.gz')
assert np.array_equal(m.Reference, G['ids'])
assert inc.shape == n.shape and inc.shape[2] == 2, 'expect (variants, lines, 2 replicates)'
assert (inc <= n).all()
wt, a, b, ab = q.T

# --- geometry -------------------------------------------------------------------
P   = [m.snp.iloc[k].str.strip().str.split(':').str[0].astype(int).to_numpy() for k in (a, b)]
st  = m.intron1.iloc[wt].str.len().values
en  = st + m.exon.iloc[wt].str.len().values
reg = [np.where(p < st, 0, np.where(p < en, 1, 2)) for p in P]      # 0 intron1, 1 exon, 2 intron2
lo_, hi_ = np.minimum(*reg), np.maximum(*reg)
NAMES = np.array(['both intron1', 'both intron2', 'spans exon',
                  'both exonic', 'exon+intron1', 'exon+intron2'])
code = np.select([(lo_ == 0) & (hi_ == 0), (lo_ == 2) & (hi_ == 2), (lo_ == 0) & (hi_ == 2),
                  (lo_ == 1) & (hi_ == 1), (lo_ == 0) & (hi_ == 1), (lo_ == 1) & (hi_ == 2)],
                 [0, 1, 2, 3, 4, 5], default=-1)
assert (code >= 0).all()
arch  = NAMES[code]
gapnt = np.abs(P[0] - P[1]); lg = np.log2(gapnt)

# --- terms ----------------------------------------------------------------------
L   = logit(np.clip(inc / np.maximum(1, n), CLIP, 1 - CLIP))       # (variants, 5, 2)
dep = np.minimum.reduce([n[wt], n[a], n[b], n[ab]])                # limiting depth per line/rep
ok  = (dep >= MIN).all(2)                                          # (pairs, 5)
g   = L[ab] - (L[a] + L[b] - L[wt])

sb   = lambda r: 2 * r / (1 + r)   # Spearman-Brown: reliability of a 2-replicate mean
def jack(stat, gi, NG):
    """Leave-one-gene-out jackknife. Returns (estimate, SE)."""
    full = stat(np.ones(len(gi), bool))
    jk   = np.stack([stat(gi != i) for i in range(NG)])
    return full, jk.std(0) * np.sqrt(NG - 1)

def panel(X):
    """Stack target line vs mean of the other lines, per replicate, over all 5 targets."""
    out = {k: [] for k in ('T0', 'T1', 'D0', 'D1', 'gene', 'lg', 'arch')}
    for j in range(5):
        use = ok[:, j] & (ok.sum(1) >= 3)          # target deep, >= 2 donor lines deep
        oth = [k for k in range(5) if k != j]
        M   = ok[:, oth][use]                      # donor availability
        don = lambda t: np.nanmean(np.where(M, X[use][:, oth, t], np.nan), 1)
        out['T0'].append(X[use][:, j, 0]); out['T1'].append(X[use][:, j, 1])
        out['D0'].append(don(0));          out['D1'].append(don(1))
        out['gene'].append(gene[use]); out['lg'].append(lg[use]); out['arch'].append(arch[use])
    d = pd.DataFrame({k: np.concatenate(v) for k, v in out.items()})
    d['T'] = (d.T0 + d.T1) / 2; d['D'] = (d.D0 + d.D1) / 2
    return d

# =================================================================================
# 1. transferability of the interaction term against spacing, raw and disattenuated
# =================================================================================
d = panel(g)
edges = np.unique(np.quantile(lg, np.linspace(0, 1, NBIN + 1)))
d['bin'] = np.digitize(d.lg.values, edges[1:-1])
gi, gl = pd.factorize(d.gene.values); NG = len(gl); crit = tdist.ppf(.975, NG - 1)

def measures(z, mask):
    c = lambda x, y: np.corrcoef(z[x].values[mask], z[y].values[mask])[0, 1]
    relT, relD = sb(c('T0', 'T1')), sb(c('D0', 'D1'))
    ro = c('T', 'D')
    # noise variance of a 2-replicate mean is Var(rep0 - rep1)/4, valid under unequal
    # replicate depths; subtracting it from Var(mean) leaves the true signal variance
    v  = np.var(z['T'].values[mask])
    vn = np.var((z.T0 - z.T1).values[mask]) / 4
    return np.array([ro, ro / np.sqrt(relT * relD), relT, np.sqrt(relT),
                     np.sqrt(max(v - vn, 0)), np.sqrt(vn)])

rows = []
for bi in sorted(d.bin.unique()):
    s = (d.bin == bi).values
    if s.sum() < 200: continue
    v, se = jack(lambda mk: measures(d, s & mk), gi, NG)
    rows.append(dict(bin=bi, gap_lo=round(2 ** edges[bi]), gap_hi=round(2 ** edges[bi + 1]),
                     pairs=int(s.sum()), r_obs=v[0], r_obs_se=se[0],
                     r_disattenuated=v[1], r_dis_se=se[1], reliability=v[2],
                     max_achievable_r=v[3], sd_true=v[4], sd_noise=v[5]))
B = pd.DataFrame(rows); B.to_csv('reliability_by_spacing.csv', index=False)

# slope across bins, jointly jackknifed so reuse of a gene across bins is respected
def slope(which):
    def f(mask):
        v = [measures(d, (d.bin == bi).values & mask)[which] for bi in B.bin]
        X = np.column_stack([np.ones(len(v)), [(edges[i] + edges[i + 1]) / 2 for i in B.bin]])
        return np.linalg.lstsq(X, np.array(v), rcond=None)[0][1]
    return f
T = []
for nm, w in [('raw', 0), ('disattenuated', 1)]:
    v, se = jack(slope(w), gi, NG)
    T.append(dict(quantity=nm, slope_per_doubling=v, se=se, lo=v - crit * se, hi=v + crit * se,
                  p=2 * tdist.sf(abs(v / se), NG - 1)))
T = pd.DataFrame(T); T['share_attenuation'] = 1 - T.slope_per_doubling[1] / T.slope_per_doubling[0]
T.to_csv('transfer_trend.csv', index=False)

# =================================================================================
# 2. true interaction magnitude by architecture, and spacing within architecture
# =================================================================================
# u is an unbiased per-pair estimate of the SQUARED true interaction:
# E[mean^2] = mu^2 + Var(mean) and E[(rep0-rep1)^2]/4 = Var(mean), so E[u] = mu^2.
# It needs no depth threshold to be unbiased, only to limit clipping bias.
u    = np.where(ok, g.mean(2) ** 2 - (g[:, :, 0] - g[:, :, 1]) ** 2 / 4, np.nan)
keep = ok.sum(1) >= 3
pr   = pd.DataFrame(dict(gene=gene, gapnt=gapnt, lg=lg, arch=arch,
                         u=np.where(keep, np.nanmean(np.where(ok, u, np.nan), 1), np.nan)))[keep]
gi2, gl2 = pd.factorize(pr.gene.values); NG2 = len(gl2); crit2 = tdist.ppf(.975, NG2 - 1)
rows = []
for c in sorted(pr.arch.unique()):
    s = (pr.arch == c).values
    if s.sum() < 150: continue
    v, se = jack(lambda mk: np.sqrt(max(pr.u.values[s & mk].mean(), 0)), gi2, NG2)
    rows.append(dict(architecture=c, pairs=int(s.sum()), median_gap=pr.gapnt[s].median(),
                     sd_true=v, lo=v - crit2 * se, hi=v + crit2 * se))
A = pd.DataFrame(rows).sort_values('median_gap')
Dg = pd.get_dummies(pr.arch, drop_first=True, dtype=float).values
y  = pr.u.values
for nm, X in [('spacing alone',      np.column_stack([np.ones(len(pr)), pr.lg.values])),
              ('within architecture', np.column_stack([np.ones(len(pr)), pr.lg.values, Dg]))]:
    v, se = jack(lambda mk: np.linalg.lstsq(X[mk], y[mk], rcond=None)[0][1], gi2, NG2)
    A.loc[len(A)] = dict(architecture=f'beta_log2gap :: {nm}', pairs=len(pr), median_gap=np.nan,
                         sd_true=v, lo=v - crit2 * se, hi=v + crit2 * se)
A.to_csv('architecture.csv', index=False)

# =================================================================================
# 2b. junction proximity, the covariate the structural classes mostly stand for
# =================================================================================
# dj = each site's distance to its nearer splice junction; jmax is the farther site's.
# Architecture is largely a coarse encoding of this, so both go in together.
dj   = [np.minimum(np.abs(p - st), np.abs(p - en)) for p in P]
pr['jmin'] = np.minimum(*dj)[keep]; pr['jmax'] = np.maximum(*dj)[keep]
pr['ljmin'] = np.log2(pr.jmin + 1);  pr['ljmax'] = np.log2(pr.jmax + 1)
rows = []
pr['jb'] = pd.qcut(pr.jmax, 6, labels=False, duplicates='drop')
for k, z in pr.groupby('jb'):
    v, se = jack(lambda mk: np.sqrt(max(pr.u.values[(pr.jb == k).values & mk].mean(), 0)), gi2, NG2)
    rows.append(dict(term=f'SD, farther site {z.jmax.min():.0f}-{z.jmax.max():.0f} nt from a junction',
                     pairs=len(z), estimate=v, lo=v - crit2 * se, hi=v + crit2 * se))
Dj = pd.get_dummies(pr.arch, dtype=float).drop(columns=['both intron1'])
cj = list(Dj.columns)
Xj = np.column_stack([np.ones(len(pr)), pr.lg.values, Dj.values, pr.ljmin.values, pr.ljmax.values])
for nm, i in ([('beta log2 spacing', 1)] +
              [(f'class {c} vs both intron1', 2 + k) for k, c in enumerate(cj)] +
              [('beta log2 junction distance, closer site', Xj.shape[1] - 2),
               ('beta log2 junction distance, farther site', Xj.shape[1] - 1)]):
    v, se = jack(lambda mk: np.linalg.lstsq(Xj[mk], pr.u.values[mk], rcond=None)[0][i], gi2, NG2)
    rows.append(dict(term=f'{nm} (adjusted for junction distance)', pairs=len(pr),
                     estimate=v, lo=v - crit2 * se, hi=v + crit2 * se))
pd.DataFrame(rows).to_csv('junction.csv', index=False)

# =================================================================================
# 3. is the interaction term more cell-type specific than a main effect?
# =================================================================================
rows = []
for nm, X in [('single A', L[a] - L[wt]), ('single B', L[b] - L[wt]),
              ('double AB', L[ab] - L[wt]), ('interaction', g)]:
    z = panel(X); gj, gjl = pd.factorize(z.gene.values); NGj = len(gjl)
    v, se = jack(lambda mk: measures(z, mk)[[0, 1, 2]], gj, NGj)
    cr = tdist.ppf(.975, NGj - 1)
    rows.append(dict(term=nm, reliability=v[2], r_obs=v[0], r_disattenuated=v[1],
                     lo=v[1] - cr * se[1], hi=v[1] + cr * se[1]))
pd.DataFrame(rows).to_csv('term_transfer.csv', index=False)

pd.set_option('display.width', 220, 'display.float_format', lambda x: f'{x:.4f}')
print(f'depth>={MIN} clip={CLIP}  pairs={len(pr)} genes={NG2}\n')
for nm, t in [('spacing bins', B), ('trend', T), ('architecture', A),
              ('junction', pd.read_csv('junction.csv')),
              ('term transfer', pd.read_csv('term_transfer.csv'))]:
    print(f'--- {nm} ---'); print(t.to_string(index=False)); print()
