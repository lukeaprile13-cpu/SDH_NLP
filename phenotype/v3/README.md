# SDH phenotypes v3 notebook: cohort, CT, NLP and outcomes

`SDH_phenotype_pipeline_v3.ipynb` holds the pipeline up to the clustering inputs (step 8). It includes every fix so far: round-trip episodes, lab limits, completeness flags, the readmission rule, the pre-operative baseline CT with the post-op classifier, and surgery seen on CT.

The LCA and the outcome models (steps 9–12) are left out until the cohort is final. They're in `../v2/`.

Code only: no data, no outputs, no aggregate counts.

`run_nlp.py` and `NLP_v5_snapshot.ipynb` are a standalone copy of the NLP runner for the v3 notebook. Put both in the notebook's folder and set `RUNNER = "run_nlp.py"`. It needs `spacy`.
