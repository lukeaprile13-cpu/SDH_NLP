# SDH phenotypes v2 pipeline

`SDH_phenotype_pipeline_v2.ipynb` holds the full v2 pipeline, run on GEMINI. Code only: no data, no outputs, no aggregate counts.

- **Part A, cohort:** encounters, the triage rule, episodes, the baseline, and the Charlson check.
- **Part B, NLP:** CT reports.
- **Part C, outcomes:** steps 4b–4e.
- **Part D, phenotypes:** LCA, K selection, 4-class profile, outcome ORs.

Changes since the first v2 draft:
- **3a:** a round-trip link joins two stays up to 30 days apart when both records show the patient was in another acute hospital in between. New column `joined_round_trip_only`.
- **3b:** lab plausibility limits. Values outside them are set to missing.
- **4b:** new flags `episode_complete`, `transferred_in` and `outside_hospital_in_episode`.
- **4c:** new flag `probable_outside_surgery` (post-op CT wording after a round trip, with no earlier SDH surgery code).
- **4d:** the readmission and re-operation denominator excludes patients discharged to another acute hospital.
- **4e:** new composite `sdh_surgery_or_transfer_out`, and the new flags are added to the output table.
