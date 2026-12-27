# Low reliability of interaction terms bounds epistasis benchmarks in splicing reporter assays

Analysis package. Pratyush Vel Shankar, Independent Researcher, Bengaluru, India.
Reanalysis of public data; no new measurements. All intervals are leave-one-unit-out
jackknives: exon groups for COMPASS, mutated positions for FAS.

## Data (public, not redistributed here)

| File | Source |
|---|---|
| `1e-2_ALL_WITH_WT.csv.gz` | github.com/skoplik/esl_mpra_2025 → `Data_Pre-Processing/Post-process_STAR_PSIs/output/`. COMPASS, 87,002 variants, per-replicate counts, 5 cell lines x 2 replicates. GEO GSE307247. |
| `GSE111316_Processed_Data_File_02.xlsx` | GEO GSE111316 (Baeza-Centurion et al., Cell 2019). FAS exon 6, 17,196 genotypes, 2 siRNA conditions x 3 replicates. sha256 `0495ee72e653d129f71e41c5e85ace4de8b65af4b3c922888fe1c2fbc78aea56`. |

## Scripts, in order of importance to the paper

| Script | Produces |
|---|---|
| `cross_context.py` | Matched-precision cross-context agreement, COMPASS, by pair geometry → `cross_context.csv` |
| `fas_crosscontext.py` | Same design on FAS, context = SF3B1 knockdown → `fas_cross_context.csv` |
| `ratio.py` | Interaction-to-main-effect ratio, both assays → `ratio_two_assays.csv` |
| `scaling_control.py` | Stratification control that qualifies the ratio → `fas_strata.csv` |
| `ceilings.py` | Per-spacing-bin reliability and ceiling, full analysis set → `ceilings.csv` |
| `paper_figures.py` | Figures 1 and 2 → `figure1.pdf`, `figure2.pdf` |
| `reliability.py` | Supporting: spacing, attenuation correction, architecture, junction distance |
| `scaling.py` | Supporting: conditions geometric terms on main-effect magnitude and WT inclusion |
| `followups.py` | Supporting: junction covariate, intron asymmetry, split-half stability |
| `vc.py`, `vc2.py` | Supporting: pair x cell-line variance decomposition |
| `figure_reliability.py` | Earlier four-panel exploratory figure, superseded by `paper_figures.py` |

## Running it

Put the two data files (see above) in the same directory as the scripts and run from there.
Every script reads and writes in the working directory.

```
python cross_context.py    1e-2_ALL_WITH_WT.csv.gz 10
python ceilings.py         1e-2_ALL_WITH_WT.csv.gz
python fas_crosscontext.py GSE111316_Processed_Data_File_02.xlsx
python scaling_control.py
python ratio.py            1e-2_ALL_WITH_WT.csv.gz
python paper_figures.py
```

`paper_figures.py` needs `ceilings.py`, `scaling_control.py` and `ratio.py` to have run first.
Requires numpy, scipy, pandas and matplotlib.

## Headline result

Single-replicate reliability:

| Term | COMPASS | FAS exon 6 |
|---|---|---|
| Single effect | 0.841 | 0.987 |
| Double effect | 0.898 | 0.906 |
| Interaction | 0.336 | 0.856 |

Ceiling against the COMPASS interaction term falls 0.762 to 0.674 across spacing bins.

## Claims tested and rejected

Kept here so the ground is not covered twice.

- Distance decay of transfer as novel — anticipated by BEND 2.0 Fig. 4C.
- Junction-proximity gradient — does not survive conditioning on main-effect magnitude.
- Upstream/downstream intron asymmetry — artefact of the fixed 20 nt downstream intron.
- Cross-context ratio as a constant — stratum-dependent, 0.34x to 3.74x, reverses in one stratum.
