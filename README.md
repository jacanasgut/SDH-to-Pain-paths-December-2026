# Social determinants of health, cognitive decline and chronic pain: two-part SEMs (BrainLat)

Structural equation models testing whether social determinants of health (SDH) relate to chronic pain
through cognitive decline (CDR), affective symptoms (depression and anxiety) and neuropsychiatric
symptoms (NPI), in cognitively normal participants and people with Alzheimer's disease (CN + AD)
from the BrainLat cohort.

> **Status (16 Dec 2026): provisional results.** In the participants added in the December data
> release, five SDH indices (alimentacion, bienes, educacion, NSE_subjetivo, trabajo_infancia)
> correlate in the opposite direction to the November participants, so they appear to be scored
> differently. The results in this repository come from the December data **before** this is
> corrected. They are kept to document the analysis, not for interpretation. In particular, the
> SDH paths are likely underestimated, and Ranks 5 and 6 did not estimate properly (standardized
> estimates above 1, bootstrap CIs of about ±4). The results will be replaced after the data are
> fixed and the models re-run.

## Files

| File / folder | Contents |
|---|---|
| `SDH_Pain_SEM_models_December.py` | All models, run as `#%%` cells (VS Code / Spyder). Cell 0 first, then any model cell. |
| `requirements.txt` | Python packages and the versions used (Python 3.14). |
| `rank1_…` to `rank6_…`, `S1_…` | One folder per model: effects table, fit table and forest plot (provisional, see Status). |

Participant data are not in this repository; the result files contain only model-level estimates.

## Models

Every model is a **two-part SEM**:

- **Part 1:** chronic pain presence (`CP_1`), whole sample.
- **Part 2:** painful sites, pain frequency and pain intensity, only participants with chronic pain.

| Cell | Model | Sample | Role |
|---|---|---|---|
| Rank 1 | One latent SDH factor → parallel mediators (latent CDR, latent affective, NPI) → pain | CN + AD | Main model |
| Rank 2 | Same as Rank 1, with an FTD dummy as covariate | CN + AD + FTD | Robustness |
| Rank 3 | One latent SDH factor → latent CDR → pain | CN + AD | Baseline |
| Rank 4 | Latent profile analysis of SDH (K = 2) → latent CDR → pain | CN + AD | Thesis-style |
| Rank 5 | Material vs psychosocial SDH factors → latent CDR → pain | CN + AD | Exploratory |
| Rank 6 | Material vs psychosocial SDH factors → global CDR score → pain | CN + AD | Weakest |
| S1 | Rank 1 + site dummies (reference: largest site) | CN + AD | Sensitivity |
| F1 | Path diagram of Rank 1, drawn from its saved results | — | Figure |

## Provisional results (December data, run of 16 Dec 2026)

Sample sizes for Rank 1: Part 1 N = 1005, Part 2 N = 315. Effects surviving FDR correction in the
main model (Rank 1), standardized:

| Effect | Estimate | p_FDR |
|---|---|---|
| SDH → CDR (Part 1 / Part 2) | 0.22 / 0.31 | .010 / .010 |
| SDH → NPI (Part 1 / Part 2) | 0.14 / 0.24 | .010 / .010 |
| Pain presence: indirect via CDR | −0.047 | .010 |
| Pain presence: indirect via NPI | 0.024 | .010 |
| Pain intensity: total effect of SDH | 0.16 | .023 |

Fit is below conventional cut-offs (Rank 1: CFI 0.885 / 0.863, RMSEA 0.083 / 0.084). The
intensity total effect does not survive adjustment for site (S1: 0.14, p_FDR .17). The indirect
effect on presence via CDR survives in Ranks 1–3 and S1.

## Methods

- **Estimation:** maximum likelihood in `semopy`, complete cases. Continuous variables are
  z-scored. Sex and age adjust the SDH factor(s), every mediator and every outcome.
- **Outcomes:** pain presence (binary) and pain frequency (ordinal) are modelled as continuous
  variables, so Part 1 is a linear probability model.
- **Pain frequency** is recoded so that higher = more often (raw codes are not in order):
  1–2/week = 1, 3–4/week = 2, 6–10/week = 3, daily = 4.
- **Effects:** standardized direct, indirect (a × b) and total effects.
- **Inference:** percentile bootstrap, 1,000 resamples (fixed seed), two-sided bootstrap p-values,
  Benjamini–Hochberg FDR correction across all effects of a model (both parts pooled).
- **Rank 4:** effects of the 0/1 profile are y-standardized (group differences in SD units), not
  directly comparable to the betas of the other models. Profile membership is fixed before the
  bootstrap (classification uncertainty is not propagated).
- **Checks printed by each cell:** fit (χ², CFI, RMSEA), negative variances, number of failed
  bootstrap resamples. Cell 0 also prints an SDH direction check comparing participants in the
  November and December data releases.

## How to run

1. Install the packages: `pip install -r requirements.txt`
2. Edit the three paths at the top of Cell 0 (`OUTDIR`, `DATA_PATH`, `NOV_PATH`).
   `NOV_PATH` is only used for the SDH direction check; if the file is missing the check is skipped.
3. Run Cell 0, then any model cell. Cell F1 needs the Rank 1 results.

A full run of all cells takes about 35 minutes, almost all of it bootstrap. For a quick test, set
`B_BOOT = 200` in a cell (results not suitable for reporting).

## Outputs

Each model cell writes to `OUTDIR/<model tag>/`:

- `<tag>_effects_FDR.csv`: every effect with bootstrap CI, p_boot, p_FDR
- `<tag>_fit.csv`: N, χ², DoF, CFI, RMSEA for Part 1 and Part 2
- `<tag>_forest.png`: forest plot; filled points survive FDR correction
