import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'pdf.fonttype':42,'font.size':9,'axes.spines.top':False,'axes.spines.right':False})
TEAL,ORANGE,BLUE,INK,MUTE,GREY='#018a7f','#b2451b','#2d5fae','#142f49','#435369','#9aa3ab'
C=pd.read_csv('out/ceilings.csv'); S=pd.read_csv('out/fas_strata.csv'); R=pd.read_csv('out/ratio_two_assays.csv')

# ---------------- Figure 1 ----------------
f=plt.figure(figsize=(7.5,3.2))
a=f.add_axes([.085,.20,.345,.66])
terms=['Single\neffect','Double\neffect','Interaction']
comp=[0.841,0.898,0.336]; fas=[0.987,0.906,0.856]
x=np.arange(3); wdt=.34
a.bar(x-wdt/2,comp,wdt,color=TEAL,label='COMPASS (5 cell lines)')
a.bar(x+wdt/2,fas,wdt,color=ORANGE,label='FAS exon 6 (2 conditions)')
for xi,v in zip(x-wdt/2,comp): a.text(xi,v+.02,f'{v:.2f}',ha='center',fontsize=8,color=INK)
for xi,v in zip(x+wdt/2,fas):  a.text(xi,v+.02,f'{v:.2f}',ha='center',fontsize=8,color=INK)
a.set(xticks=x,xticklabels=terms,ylim=(0,1.26),ylabel='Single-replicate reliability')
a.legend(frameon=False,fontsize=7.5,loc='upper center',bbox_to_anchor=(.5,1.02),ncol=1,handlelength=1.1)
a.set_title('A',loc='left',weight='bold'); a.grid(axis='y',alpha=.18)
b=f.add_axes([.58,.20,.355,.66])
mid=np.sqrt(C.gap_lo*C.gap_hi)
b.errorbar(mid,C.ceiling,yerr=1.96*C.ceiling_se,color=BLUE,lw=2,marker='o',ms=5,elinewidth=1.2)
b.fill_between(mid,C.ceiling,1.0,color=BLUE,alpha=.07)
b.text(mid.iloc[2],.90,'unreachable',fontsize=8,color=MUTE,ha='center')
b.set(xscale='log',xticks=[10,20,40,80,160],xticklabels=[10,20,40,80,160],
      ylim=(.55,1.02),xlabel='Spacing between the two variants (nt)',
      ylabel='Maximum achievable correlation')
b.set_title('B',loc='left',weight='bold'); b.grid(axis='y',alpha=.18)
f.text(.085,.030,'Fig 1. (A) The interaction term is the worst-measured quantity in both assays. '
       '(B) The ceiling it imposes in COMPASS falls with spacing.',fontsize=7.5,color=MUTE)
f.savefig('out/figure1.pdf'); f.savefig('out/figure1.png',dpi=150)

# ---------------- Figure 2 ----------------
g=plt.figure(figsize=(7.8,3.6))
c=g.add_axes([.105,.26,.275,.60])
lbl=['FAS\nSF3B1 knockdown','COMPASS\n5 cell lines']
xx=np.arange(2)
c.bar(xx-.18,R.main_pct,.34,color=GREY,label='main effect')
c.bar(xx+.18,R.inter_pct,.34,color=ORANGE,label='interaction')
for i,(m,v) in enumerate(zip(R.main_pct,R.inter_pct)):
    c.text(i-.18,m+.4,f'{m:.1f}',ha='center',fontsize=8,color=INK)
    c.text(i+.18,v+.4,f'{v:.1f}',ha='center',fontsize=8,color=INK)
c.set(xticks=xx,xticklabels=lbl,ylabel='% of reproducible signal\nlost crossing context',ylim=(0,17.5))
c.legend(frameon=False,fontsize=7.5); c.set_title('A',loc='left',weight='bold'); c.grid(axis='y',alpha=.18)
dax=g.add_axes([.60,.26,.375,.60])
sub=S[S.stratum.str.contains('quartile')].copy()
sub['grp']=np.where(sub.stratum.str.startswith('main'),'main-effect magnitude','additive prediction')
yy=np.arange(len(sub))[::-1]
cols=[TEAL if gp=='main-effect magnitude' else BLUE for gp in sub.grp]
dax.errorbar(sub.ratio,yy,xerr=[sub.ratio-sub.lo,sub.hi-sub.ratio],fmt='o',ms=5,lw=0,
             elinewidth=1.3,ecolor=cols,mfc='none',mec='none')
for i,(r_,y_,col) in enumerate(zip(sub.ratio,yy,cols)): dax.plot(r_,y_,'o',ms=5,color=col)
dax.axvline(1,color=INK,ls='--',lw=.9,alpha=.6)
pooled=S[S.stratum=='all pairs'].ratio.iloc[0]
dax.axvline(pooled,color=ORANGE,ls=':',lw=1.2)
dax.text(pooled+.08,len(sub)-.4,'pooled 2.92x',fontsize=7.5,color=ORANGE)
dax.set(yticks=yy,yticklabels=[s.replace('main-effect magnitude ','main-effect ').replace(
        'additive prediction ','additive pred. ') for s in sub.stratum],
        xlabel='Interaction / main-effect ratio',xlim=(-.2,7))
dax.set_title('B',loc='left',weight='bold'); dax.grid(axis='x',alpha=.18)
dax.tick_params(axis='y',labelsize=7.5)
g.text(.045,.085,'Fig 2. (A) Interactions lose about three times more signal than main effects on crossing context,',
       fontsize=7.5,color=MUTE)
g.text(.045,.030,'in both assays. (B) In FAS that ratio is not stable across strata, and reverses in one.',
       fontsize=7.5,color=MUTE)
g.savefig('out/figure2.pdf'); g.savefig('out/figure2.png',dpi=150)
print('wrote figure1 and figure2')
