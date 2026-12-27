# Cross-context agreement of splicing epistasis, measured without attenuation correction.
#
# Each cell line has two replicates. Correlating one replicate against another carries
# exactly one replicate's noise on each side, whether the two replicates come from the
# same cell line or from different ones. So
#     r_within  = corr(line L rep1, line L rep2)
#     r_between = corr(line L rep i, line M rep j)
# are attenuated by the same factor lambda, and
#     (r_within - r_between) / r_within = 1 - rho_true
# estimates the true cross-cell-type correlation with no reliability estimate anywhere.
# This matters because the interaction term's single-replicate reliability is ~0.34,
# inside the range where dividing by an estimated reliability amplifies error instead
# of removing it.
#
# Input: the COMPASS processed PSI table from github.com/skoplik/esl_mpra_2025
# Writes: cross_context.csv
import numpy as np, pandas as pd, sys
from scipy.special import logit
from scipy.stats import t as tdist

PATH = sys.argv[1] if len(sys.argv) > 1 else '1e-2_ALL_WITH_WT.csv.gz'
MIN  = int(sys.argv[2]) if len(sys.argv) > 2 else 10
LINES, REPS = ['HEK', 'HeLa', 'K562', 'MCF7', 'HMC3'], [1, 2]

cols = ['Reference', 'wt_reference', 'snp', 'seq_type', 'gene_exon', 'intron1', 'exon']
for L in LINES:
    for r in REPS: cols += [f'{L}_rep{r}_included', f'{L}_rep{r}_excluded']
d = pd.read_csv(PATH, usecols=cols, low_memory=False).set_index('Reference')

# WT / A / B / AB quartets: a double's two substitutions must both exist as singles
sing = d[d.seq_type == 'single']
key  = {(w, s): i for i, (w, s) in zip(sing.index, zip(sing.wt_reference, sing.snp))}
dbl  = d[d.seq_type == 'double']
rows = []
for i, (w, s) in zip(dbl.index, zip(dbl.wt_reference, dbl.snp)):
    a, b = [x.strip() for x in s.split(';')]
    ia, ib = key.get((w, a)), key.get((w, b))
    if ia is not None and ib is not None:
        rows.append((w, ia, ib, i, int(a.split(':')[0]), int(b.split(':')[0])))
q   = np.array(rows)
pos = {r: k for k, r in enumerate(d.index)}
idx = np.vectorize(pos.get)(q[:, :4])
st  = d.intron1.str.len().to_numpy()[idx[:, 0]]
en  = st + d.exon.str.len().to_numpy()[idx[:, 0]]
nex = ((q[:, 4] >= st) & (q[:, 4] < en)).astype(int) + ((q[:, 5] >= st) & (q[:, 5] < en)).astype(int)

Lg, Tt = {}, {}
for L in LINES:
    for r in REPS:
        inc = np.nan_to_num(d[f'{L}_rep{r}_included'].to_numpy(float))
        exc = np.nan_to_num(d[f'{L}_rep{r}_excluded'].to_numpy(float))
        tot = inc + exc
        Lg[(L, r)] = logit(np.clip(np.divide(inc, np.maximum(tot, 1)), .01, .99))
        Tt[(L, r)] = tot

def analyse(sub=None, label='all'):
    us = np.ones(len(q), bool)
    for L in LINES:
        for r in REPS: us &= (Tt[(L, r)][idx] >= MIN).all(1)
    if sub is not None: us &= sub
    if us.sum() < 300: return []
    gi, gl = pd.factorize(d.gene_exon.to_numpy()[idx[:, 0]][us]); NG = len(gl)
    crit = tdist.ppf(.975, NG - 1)
    def T(nm, L, r):
        v = Lg[(L, r)]
        w, a, b, ab = [v[idx[:, k]] for k in range(4)]
        return {'single': a - w, 'double': ab - w,
                'interaction': ab - (a + b - w)}[nm][us]
    out = []
    for nm in ['single', 'double', 'interaction']:
        def stat(mask):
            rw = [np.corrcoef(T(nm, L, 1)[mask], T(nm, L, 2)[mask])[0, 1] for L in LINES]
            rb = [np.corrcoef(T(nm, A, ra)[mask], T(nm, B, rb_)[mask])[0, 1]
                  for i, A in enumerate(LINES) for B in LINES[i + 1:]
                  for ra in REPS for rb_ in REPS]
            w, b = np.mean(rw), np.mean(rb)
            return np.array([w, b, 100 * (w - b) / w])
        f  = stat(np.ones(len(gi), bool))
        jk = np.stack([stat(gi != i) for i in range(NG)])
        se = jk.std(0) * np.sqrt(NG - 1)
        out.append(dict(subset=label, term=nm, pairs=int(us.sum()), groups=NG,
                        r_within=f[0], r_between=f[1], pct_lost=f[2], se=se[2],
                        lo=f[2] - crit * se[2], hi=f[2] + crit * se[2],
                        rho_true=1 - f[2] / 100,
                        rho_lo=1 - (f[2] + crit * se[2]) / 100,
                        rho_hi=1 - (f[2] - crit * se[2]) / 100,
                        p=2 * tdist.sf(abs(f[2] / se[2]), NG - 1)))
    return out

res = analyse()
for lab, sub in [('both exonic', nex == 2), ('one exonic one intronic', nex == 1),
                 ('both intronic', nex == 0)]:
    res += analyse(sub, lab)
R = pd.DataFrame(res); R.to_csv('cross_context.csv', index=False)
pd.set_option('display.width', 220, 'display.float_format', lambda v: f'{v:.3f}')
print(R[['subset','term','pairs','groups','r_within','r_between','pct_lost','rho_true',
         'rho_lo','rho_hi','p']].to_string(index=False))
