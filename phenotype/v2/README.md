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

Changes in the CT fix:
- **2c:** the baseline CT must be pre-operative. A rule-based post-op classifier with negation; a report mentioning only old surgery is still a baseline (flagged `ct_prior_surgery`). Window: 24 h before to 72 h after time zero. Choice order: pre-op, then mentions the SDH, then plain over vessel, then earliest. New flag `ct_postop`.
- **4:** keeps the CT flags.
- **4c:** uses the same post-op rule.
- **4f (new):** surgery seen on CT (`later_ct_postop`, `previous_sdh_surgery`, `sdh_surgery_code_or_ct`).
- **6a re-run:** the NLP runs only on reports that changed.
- **8:** patients with no pre-op CT are left out of clustering.
