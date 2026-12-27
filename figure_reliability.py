import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'pdf.fonttype': 42, 'font.size': 10,
                     'axes.spines.top': False, 'axes.spines.right': False})
TEAL, ORANGE, BLUE, INK, MUTE, GREY = '#018a7f', '#b2451b', '#2d5fae', '#142f49', '#435369', '#9aa3ab'

B = pd.read_csv('reliability_by_spacing.csv')
A = pd.read_csv('architecture.csv'); A = A[~A.architecture.str.startswith('beta_')]
J = pd.read_csv('junction.csv')
Tm = pd.read_csv('term_transfer.csv')
JB = J[J.term.str.startswith('SD, farther')].copy()
JB['lo_nt'] = JB.term.str.extract(r'site (\d+)-').astype(float)
JB['hi_nt'] = JB.term.str.extract(r'-(\d+) nt').astype(float)
JB['mid'] = (JB.lo_nt + JB.hi_nt) / 2

f = plt.figure(figsize=(11.5, 9.2))
f.text(.055, .955, 'The interaction term is half as reliable as a main effect, and that explains the distance law',
       fontsize=15.5, weight='bold', color=INK)
f.text(.055, .922, 'Exploratory reanalysis of COMPASS  /  two replicates per cell line, '
                   '7,693 pairs, 98 genes, limiting depth \u2265 30', fontsize=10, color=MUTE)

# ---- A -------------------------------------------------------------------------
a = f.add_axes([.075, .565, .33, .285])
x = np.log2(np.sqrt(B.gap_lo * B.gap_hi))
a.errorbar(x, B.r_obs, yerr=1.96 * B.r_obs_se, color=TEAL, lw=2, marker='o', ms=5, elinewidth=1.3)
a.errorbar(x, B.r_disattenuated, yerr=1.96 * B.r_dis_se, color=ORANGE, lw=2, marker='o', ms=5,
           elinewidth=1.3)
a.axhline(B.r_disattenuated.mean(), color=ORANGE, lw=.9, ls='--', alpha=.45, zorder=0)
a.plot(x, B.reliability, color=GREY, lw=1.5, ls=':', marker='.', ms=4)
for yy, t, c in [(B.r_disattenuated.iloc[-1], 'corrected for\nreliability', ORANGE),
                 (B.r_obs.iloc[-1] - .005, 'as measured', TEAL),
                 (B.reliability.iloc[-1] - .055, 'replicate\nreliability', GREY)]:
    a.text(x.iloc[-1] + .14, yy, t, color=c, fontsize=9, va='center')
tk = [12, 24, 48, 96]
a.set(xticks=np.log2(tk), xticklabels=tk, xlim=(x.min() - .3, x.max() + 1.9), ylim=(.3, 1.05),
      xlabel='Spacing between the two variants (nt)', ylabel='Cross-cell-line agreement (r)')
a.set_title('A   Transfer of the interaction term', loc='left', pad=10, weight='bold')
a.grid(axis='y', alpha=.18)

# ---- B -------------------------------------------------------------------------
b = f.add_axes([.575, .565, .345, .285])
o = A.sort_values('median_gap')
b.errorbar(o.median_gap, o.sd_true, yerr=[o.sd_true - o.lo, o.hi - o.sd_true],
           fmt='o', color=BLUE, ms=6, elinewidth=1.3, lw=0)
for _, r in o.iterrows():
    up = r.architecture not in ('both intron1', 'exon+intron1')
    b.annotate(r.architecture, (r.median_gap, r.sd_true + (.05 if up else -.05)), fontsize=8.5,
               color=MUTE, ha='center', va='bottom' if up else 'top')
b.set(xlabel='Median spacing of the class (nt)', ylabel='True interaction SD (logit)',
      xlim=(-6, 152), ylim=(.20, .93))
b.set_title('B   No trend across structural classes', loc='left', pad=10, weight='bold')
b.grid(axis='y', alpha=.18)

# ---- C -------------------------------------------------------------------------
CO = pd.read_csv('conditioning.csv')
c = f.add_axes([.075, .185, .33, .285])
specs = ['geometry only', '+ main-effect magnitude', '+ magnitude + WT inclusion']
terms = [('spacing', TEAL), ('junction, far site', GREY), ('spans exon', BLUE)]
xp = np.arange(len(specs))
for nm, col in terms:
    z = CO[CO.term == nm].set_index('model').loc[specs]
    off = -.08 if nm == 'spacing' else (.08 if nm == 'spans exon' else 0)
    c.errorbar(xp + off, z.estimate, yerr=[z.estimate - z.lo, z.hi - z.estimate],
               color=col, lw=1.8, marker='o', ms=6, elinewidth=1.3)
c.axhline(0, color=INK, lw=.9, ls='--', alpha=.5)
c.text(2.12, CO[(CO.term=='spans exon')].estimate.iloc[-1], 'exon-flanking\nexcess', color=BLUE,
       fontsize=8.5, va='center')
c.text(2.12, -.045, 'spacing', color=TEAL, fontsize=8.5, va='center')
c.text(2.12, .01, 'junction', color=GREY, fontsize=8.5, va='center')
c.set(xticks=xp, xticklabels=['geometry\nonly', '+ main-effect\nmagnitude', '+ WT\ninclusion'],
      xlim=(-.4, 3.0), ylabel='Coefficient on true squared interaction')
c.set_title('C   Only two terms survive conditioning', loc='left', pad=10, weight='bold')
c.grid(axis='y', alpha=.18); c.tick_params(axis='x', labelsize=8.5)

# ---- D -------------------------------------------------------------------------
d = f.add_axes([.575, .185, .345, .285])
lab = ['single A', 'single B', 'double AB', 'interaction']
Tm = Tm.set_index('term').loc[lab].reset_index()
yy = np.arange(len(Tm))[::-1]
for i, r in Tm.iterrows():
    d.plot([r.r_obs, r.r_disattenuated], [yy[i], yy[i]], color=GREY, lw=1.4, zorder=1)
d.scatter(Tm.r_obs, yy, color=TEAL, s=38, zorder=3)
d.scatter(Tm.r_disattenuated, yy, color=ORANGE, s=38, zorder=3)
d.text(Tm.r_obs.iloc[3], yy[3] + .32, 'as measured', color=TEAL, fontsize=9, ha='center')
d.text(Tm.r_disattenuated.iloc[3] + .005, yy[3] + .32, 'corrected', color=ORANGE, fontsize=9,
       ha='center')
d.set(yticks=yy, yticklabels=['Single effect, A', 'Single effect, B', 'Double effect, AB',
                              'Interaction term'],
      xlim=(.48, 1.03), ylim=(-.8, 3.8), xlabel='Cross-cell-line agreement (r)')
d.set_title('D   Context specificity is overstated', loc='left', pad=10, weight='bold')
d.grid(axis='x', alpha=.18)

for t, yv in [('A   Agreement between one cell line and the mean of the others. Correction divides by '
               'the geometric mean of the two sides\u2019 two-replicate reliabilities.', .115),
              ('B   Noise-corrected interaction SD per structural class. The widest class, variants '
               'flanking the exon on both sides, is the strongest.', .083),
              ('C   Main effects are larger near splice junctions, an established result, and the junction '
               'gradient does not outlive it. Spacing and the exon-flanking excess do.', .051),
              ('D   The interaction term is half as reliable as a main effect, so its raw cross-line '
               'agreement understates transferability. Descriptive throughout.', .019)]:
    f.text(.055, yv, t, fontsize=8.8, color=INK if yv > .03 else MUTE)
f.savefig('reliability.pdf'); f.savefig('reliability_preview.png', dpi=105)
print('wrote reliability.pdf, reliability_preview.png')
