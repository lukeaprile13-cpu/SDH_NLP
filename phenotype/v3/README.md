# SDH phenotypes v3 notebook: cohort, CT, NLP and outcomes

`SDH_phenotype_pipeline_v3.ipynb` holds the pipeline up to the clustering inputs (step 8). It includes every fix so far: round-trip episodes, lab limits, completeness flags, the readmission rule, the pre-operative baseline CT with the post-op classifier, and surgery seen on CT.

The LCA and the outcome models (steps 9–12) are left out until the cohort is final. They're in `../v2/`.

Code only: no data, no outputs, no aggregate counts.

`run_nlp.py` and `NLP_v5_snapshot.ipynb` are a standalone copy of the NLP runner for the v3 notebook. Put both in the notebook's folder and set `RUNNER = "run_nlp.py"`. It needs `spacy`.

## Analysis notebook (`SDH_v3_analysis_steps9-27.ipynb`)

Steps 9–27, in run order. The same cells are Part E of the main v3 notebook.

| Step | What it does | Needs first |
|---|---|---|
| 9 setup | inputs and helper functions (fits nothing); hemoglobin and creatinine standardized within sex (`SEX_STD`) | – |
| 9 | LCA, 1–8 classes: BIC, SABIC, entropy | 9 setup |
| 10 | final K (20 starts, 2 refits) -> `step10_classes.csv` | 9 setup |
| 11 | class profile | 10 |
| 12 / 12b | odds ratios by class / added value over age + CT | 11 / 12 |
| 13 | macrocytosis (separate paper) | 10 |
| 14 / 14b | sub-classes within each class / small-SDH report check | 9 setup, 11 |
| 14c | names phenotypes and sub-groups by rule -> `step14c_phenotype_names.csv` | 14 |
| 14d | coagulopathic sub-groups vs labs and diagnoses | 14c |
| 15 | elbow plots and bootstrap stability (records each refit's fit, 10 starts; use 50+ starts for the final run) | 9 setup, 14c |
| 16 | outcome checks and all-cause readmission | 10 |
| 17 | frailty (FI-Lab from labs, Hospital Frailty Risk Score from codes): are the phenotypes just frailty? | 14c |
| 18 | treatments by phenotype: reversal agents, anticoagulants, transfusion (inventory) | 14c |
| 19 | treatment by phenotype (TXA, vitamin K / PCC): overlap-weighted ORs and heterogeneity test (exploratory) | 17, 18 |
| 20 | discharge outcomes: home or rehab; home among survivors not from long-term care | 14c |
| 21 | checklist: local independence; frailty without the clustering labs | 14c |
| 22 | bedside classifier (forward selection, flowchart, death AUC) | 14c |
| 23 | temporal validation: fit on early years, test on later years | 9 setup, 14c |
| 24 | blinded clinician chart review: review sheet (part A), agreement (part B) | 14c |
| 25 | hygroma wording by phenotype; in-hospital survival (Kaplan-Meier, cumulative incidence, hazard ratios) | 14c |
| 26 | sex-specific scaling of hemoglobin and creatinine: refit and compare with the current phenotypes | 9 setup, 14c |
| 27 | sex analysis (SAGER): phenotype distribution and profile by sex, outcomes by sex with phenotype x sex interaction, cumulative incidence of death by sex | 14c |
| 27b | surgery by sex in the older, large isolated SDH phenotype: step-by-step adjustment for CT features, comorbidity, frailty, blood thinners, hospital and year | 14c, 17, 18 |
| 27c | same bleed by sex (smaller intracranial volume hypothesis): mass effect at the same thickness, death at the same bleed, sex x size interaction for surgery | 14c, 17 |
| 28 | pre-specified robustness analyses (separate scripts in `step28/`, see its README): included vs excluded, baseline timing, missingness, refits, model selection and bootstrap, frozen temporal validation, cross-validated prognostic value, competing risks, NLP validation per variable | 14c, 17, 18 |

## After NLP validation: rerun order

1. Fix the NLP rules found in validation, update `NLP_v5_snapshot.ipynb`, and rerun the NLP on **all** reports (step 6).
2. Rerun steps 6c and 8 (clustering inputs).
3. Rerun steps 9 setup, 9 and 10. Check that the elbow still points to 4; if it doesn't, set `K` in step 10.
4. Run 11, 12, 12b, 14, 14b, then **14c**, and check that the printed profiles match the names. Then run 14d, 15 to 27 (step 23 also needs step 9 setup).
5. Steps 13 (macrocytosis) and 16 only need step 10.
6. Step 28: run `step28/f_nlp_validation.py` first; drop any CT variable that fails, then the other step 28 scripts with `STEP28_MODE=final`.

Names come from rules in 14c, not from class numbers, so later steps keep working if the class numbers change after a refit.
