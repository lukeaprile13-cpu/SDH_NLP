# Step 28: pre-specified robustness analyses

Code for the step 28 analysis plan. These scripts check whether the four phenotypes and their outcome links survive the reviewers' concerns. Every script reads the v3 outputs in `OUT` and writes `step28_*.csv` files there.

Output is aggregate only. Counts under 6 are shown as `<6`, and hospitals are never named.

## How to run

**Notebook:** `SDH_step28_robustness.ipynb` has everything in one file (same code). Run the settings and shared-code cells, then A, B, E, D, C. F waits for the radiologists. The scripts below do the same thing from a terminal.

Run the scripts on GEMINI from this folder:

```bash
cd phenotype/v3/step28
python a_cohort_checks.py            # minutes
python f_nlp_validation.py --template   # layout of the radiologists' reference sheet
python f_nlp_validation.py           # once nlp_validation_reference.csv is in OUT
python b_refits.py                   # ~11 refits (add "dropone" for the 22 drop-one refits)
python e_competing.py                # minutes
python d_prognostic.py               # 5 clustering fits (one per fold)
python c_stability.py                # the slow one
```

- **Mode.** The default mode is a *rehearsal*: 10 random starts per fit and 10 bootstrap samples, to check the code runs. For the real run, set `STEP28_MODE=final`, which uses 50 starts and 100 bootstrap samples.
- **Cores.** `STEP28_JOBS` is the number of fits run in parallel (default 4). Set it to the number of cores you can use.
- **Parts.** Each script runs all its parts. To run only some, name them, for example `python a_cohort_checks.py 3 32`.
- **Order.** Run `a_cohort_checks.py 4a` before `b_refits.py baseline24`, because it writes `step28_baseline_restriction.parquet`.
- **Step 2c.** Re-run step 2c once. It now also saves `step2_ct_candidates.parquet` (every candidate head CT, no report text), which the CT-choice check (part 30) needs.

## What each script does

| Script | Plan item | What it answers |
| --- | --- | --- |
| `a_cohort_checks.py` | 3, 4a, 6, 9, Q29, Q30, Q32 | Included vs excluded (one reason per patient, SMDs); whether labs came before reversal, TXA or blood products; missingness; hospital variation (fixed effect, random intercept, GEE); which inputs separate the groups; baseline CT choice; small SDH split into isolated vs with other injury |
| `b_refits.py` | 4, 6, 10, 13, Q29, Q31 | Refits: 24 h / pre-treatment baseline, a "not tested" indicator, labs-only, CT-only, without INR and/or aPTT, drop-one, acute vs chronic, thickness in mm. Each is compared with the current phenotypes on the same patients (ARI, Jaccard, naming rule, death ORs) |
| `c_stability.py` | 2, 5, 12 | K = 1 to 8 with every start fitted separately (best log-likelihood, share of starts reaching it, BIC, AIC, entropy); the distinct K = 4 solutions; bootstrap stability; frozen temporal validation; sub-group stability |
| `d_prognostic.py` | 8, 11, 14 | Models 1 to 7 with clustering refitted inside each cross-validation fold (AUC with CI, AUC differences, calibration, Brier); age bands; assignment certainty |
| `e_competing.py` | 7 | Discharge home, death and SDH surgery as competing risks (Aalen-Johansen, cause-specific Cox); a 48 h landmark for surgery; readmission limitation |
| `f_nlp_validation.py` | 1 | NLP vs the adjudicated reference per CT variable, with metrics by variable type, agreement between reviewers before adjudication, and a pass/fail decision against pre-set criteria |
| `common.py` | | Shared code: input scaling identical to step 9, fitting, profile-based naming, matching, privacy helpers, the master results table |

## Naming rule

The rule names the groups from their profile, never from outcomes:

1. The group with the highest SAH share is young TBI.
2. Of the rest, the group with the highest median RDW is multimorbid.
3. Of the last two, the group with more patients at thickness ≥10 mm is older, large SDH; the other is the small SDH group.

Step 14c used "most thickness not measured" for the third step. The new rule avoids using missing data as a label. `b_refits.py` prints whether both rules give the same names for the current model.

## Master results table

Each script saves `step28_master_<script>.csv`. Every estimate is stored with its sample, n, reference group, covariates, model type, 95% CI and p, so numbers in the paper can be checked against one source.
