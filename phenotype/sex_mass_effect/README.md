# Sex and mass effect in SDH (separate paper)

`sex_mass_effect.py` asks whether the same subdural hematoma thickness causes more midline shift in women
(smaller intracranial volume), and whether outcomes and surgery track shift rather than thickness.

Code only: no data, no outputs, no aggregate counts.

- Runs on GEMINI after the v3 pipeline (steps 4, 4f, 8, 17, 18; 14c optional). Set `OUT` at the top.
- Uses NLP thickness and midline shift in mm: results are preliminary until NLP validation is done.
- Main cohort: unilateral SDH with thickness in mm. Main outcome: midline shift >= 5 mm.
- Outputs: `sexme_table1.csv`, `sexme_results.csv`, `sexme_bins.csv`, `sexme_figure.png`. Counts under 6 are shown as "<6".
