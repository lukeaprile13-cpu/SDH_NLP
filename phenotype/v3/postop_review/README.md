# Post-op CT review

This is a human check of the step 2c rule that removes post-operative head CTs. Everything runs on GEMINI, and no report text leaves it.

1. Run `python a_make_sample.py` to draw a blinded sample of about 200 reports, stratified as follows:
   - A: the rule says post-op.
   - B: only old surgery is mentioned.
   - C: the rule says pre-op, but the report has surgery or planning words.
   - D: the rule says pre-op and the report is plain.

   The rule's answer goes to `postop_review_key.csv`. Don't open that file until you've finished labelling.
2. Run `shiny::runApp("app.R")` in RStudio. This needs the `shiny` package. Set `DIR` at the top of `app.R`, or set the env var `POSTOP_REVIEW_DIR`. Enter your initials and label each report. Answers save after every report, so you can stop and come back.
3. Run `python b_score.py` to get the following, with Wilson CIs and stratum-weighted estimates:
   - sensitivity, specificity, PPV and NPV;
   - results for old-surgery-only reports and for planning scans.

   This writes `postop_review_results.csv` with aggregates only, small cells shown as `<6`. It also lists the disagreements by review_id so you can re-read them in the app.

The rules in `a_make_sample.py` are copied from pipeline v3, step 2c. If step 2c changes, update them here too.
