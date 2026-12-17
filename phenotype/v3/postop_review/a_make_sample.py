# =====================================================================
# POST-OP CT REVIEW - 1. MAKE THE BLINDED SAMPLE   (run on GEMINI; report text never leaves GEMINI)
# Re-reads every head CT report in the step 2c window, applies the SAME post-op rule as step 2c, and draws a
# stratified sample for a human to label in the Shiny app (app.R). The rule's answer is NOT in the review file.
#
# Strata (unit = one report):
#   A rule_postop     rule says post-op from the report's words
#   B rule_old_only   mentions only OLD surgery -> rule keeps it as a baseline (pre-op) CT
#   C pre_suspicious  rule says pre-op, but the report has a word that hints at surgery or planning
#                     (pneumocephalus, staples, drain, catheter, evacuation, operative, planning, navigation,
#                     stealth, pre-op, a negated or eye/sinus surgery word ...)  -> where misses would hide
#   D pre_plain       rule says pre-op, no such words  (random)
# Weighted results (b_score.py) use the stratum sizes, so over-sampling B and C does not bias the totals.
#
# Output (in OUT/postop_review/):
#   postop_review_sample.csv  review_id, ct_name, hours_from_t0, report        -> open in the app
#   postop_review_key.csv     review_id, genc_id, stratum, rule answers        -> do NOT open until labelling is done
#   postop_review_strata.csv  stratum sizes (counts only)
# =====================================================================
import argparse, re, warnings
from pathlib import Path
import numpy as np, pandas as pd
import pyarrow.parquet as pq
warnings.filterwarnings("ignore", message="This pattern is interpreted as a regular expression")

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="/mnt/nfs/project/subdural_hematoma_endotypes/gemini_sdh_cohort_v1")
ap.add_argument("--out", default="/mnt/nfs/home/sdh_endotypes/sdh_phenotype_outputv2")
ap.add_argument("--n", default="60,30,60,50", help="reports per stratum A,B,C,D (total ~200)")
ap.add_argument("--seed", type=int, default=2026)
args, _ = ap.parse_known_args()
DATA, OUT = Path(args.data), Path(args.out)
RDIR = OUT / "postop_review"; RDIR.mkdir(exist_ok=True)
LOOKBACK_H, MAX_H = 24, 72

# --- the step 2c rules, copied exactly (keep in sync with SDH_phenotype_pipeline_v3.ipynb, step 2c) ---
BODY_PART_HEAD = r"head|^hn$"
NAME_HEAD      = r"head|brain|facial bone|orbit"
FACE           = r"facial|\bface\b|orbit|sinus|mastoid|temporal bone|petrous"
POSTOP   = (r"burr|craniotom|craniectom|craniostom|post[\s-]?op|post[\s-]?surg|bone flap|subdural drain|extra[\s-]?axial drain"
            r"|drainage catheter|ventricular drain|drain in situ|surgical drain"
            r"|(?:s/p|status post|status following|following|interval)[^.]{0,30}evacuat|has been (?:interval )?evacuat"
            r"|remov\w*[^.]{0,30}(?:drain|catheter)")
RECENT   = (r"drain|catheter|pneumoceph|expected post[\s-]?(?:op|surg)|post[\s-]?op(?:erative)? day|post[\s-]?op ct|"
            r"scalp|staple|interval (?:\w+\s+){0,4}(?:craniotom|craniectom|burr|evacuat)|status (?:post|following) (?:\w+\s+){0,3}evacuat|"
            r"partial evacuat|has been (?:interval )?evacuat|early post|recent")
OLD      = (r"(?:remote|old|previous|prior|history of|healed|longstanding)\s+(?:\w+\s+){0,3}(?:craniotom|craniectom|burr|surg|operat|cranioplast)"
            r"|chronic post[\s-]?(?:op|surg)|post[\s-]?surgical (?:\w+\s+){0,2}(?:remote|old)")
NOT_HEAD = r"lens|globe|orbit|cataract|sinus|mastoid|dental|ocular|septopl|turbin"
NEG      = r"\b(no|not|without|negative for|no evidence of|resolved)\b[^.]{0,40}$"
NO_CHANGE = r"\bno\s+(?:\w+\s+)?change\w*"

def says(text, rx, skip=None):
    for sent in re.split(r"(?<=[.;\n])\s+", str(text).lower()):
        m = re.search(rx, sent)
        if m and not re.search(NEG, re.sub(NO_CHANGE, "", sent[:m.start()])) and not (skip and re.search(skip, sent)):
            return True
    return False

# words that hint at surgery or planning but do NOT make the rule say post-op (stratum C)
SUSPECT = (POSTOP + r"|pneumoceph|staple|drain|catheter|evacuat|operat|surgical|surgery|planning|navigation|stealth"
           r"|pre[\s-]?op|cranioplast|shunt|hemostatic|gelfoam")

# --- read head CT reports in the window (same as step 2c) ---
enc = pd.read_parquet(OUT / "step1_encounters.parquet", columns=["genc_id", "time_zero"])
enc["genc_id"] = enc.genc_id.astype(str)
t0 = pd.Series(pd.to_datetime(enc.time_zero).values, index=enc.genc_id)
parts = []
cols = ["genc_id", "modality_mapped", "body_part_mapped", "test_name_raw", "performed_date_time", "imaging_result"]
for batch in pq.ParquetFile(DATA / "raw/radiology.parquet").iter_batches(columns=cols, batch_size=50_000):
    b = batch.to_pandas()
    b["genc_id"] = b.genc_id.astype(str)
    b = b[b.genc_id.isin(t0.index) & b.modality_mapped.eq("CT")]
    part = b.body_part_mapped.fillna("").astype(str).str.strip().str.lower()
    name = b.test_name_raw.fillna("").astype(str).str.lower()
    b = b[part.str.contains(BODY_PART_HEAD) | name.str.contains(NAME_HEAD)]
    b = b[b.imaging_result.fillna("").str.strip().ne("")]
    b["ct_time"] = pd.to_datetime(b.performed_date_time, errors="coerce")
    b["hours_from_t0"] = (b.ct_time - b.genc_id.map(t0)).dt.total_seconds() / 3600
    b = b[b.hours_from_t0.between(-LOOKBACK_H, MAX_H)]
    parts.append(b[["genc_id", "ct_time", "hours_from_t0", "test_name_raw", "imaging_result"]])
c = pd.concat(parts).rename(columns={"test_name_raw": "ct_name", "imaging_result": "report"})
c = c.drop_duplicates(["genc_id", "ct_time", "report"])
nm = c.ct_name.fillna("").astype(str).str.lower()
c = c[~(nm.str.contains(FACE) & ~nm.str.contains(r"head|brain"))].copy()        # face-only scans never used

# --- the rule, per report ---
low = c.report.fillna("").str.lower()
c["words"] = c.report.map(lambda r: says(r, POSTOP, skip=NOT_HEAD))
c["rule_old_only"] = c.words & ~low.str.contains(RECENT) & low.str.contains(OLD)
c["rule_postop_words"] = c.words & ~c.rule_old_only
first_po = c[c.rule_postop_words].groupby("genc_id").ct_time.min()
c["rule_postop_final"] = c.rule_postop_words | (c.ct_time >= c.genc_id.map(first_po))   # incl. "after a post-op CT"
c["stratum"] = np.select(
    [c.rule_postop_words, c.rule_old_only, low.str.contains(SUSPECT)],
    ["A rule_postop", "B rule_old_only", "C pre_suspicious"], default="D pre_plain")

# --- stratified sample, at most one report per encounter ---
STRATA = ["A rule_postop", "B rule_old_only", "C pre_suspicious", "D pre_plain"]
want = dict(zip(STRATA, [int(x) for x in args.n.split(",")]))
c = c.sample(frac=1, random_state=args.seed)
pick = []
used = set()
for s, n in want.items():
    g = c[(c.stratum == s) & ~c.genc_id.isin(used)].drop_duplicates("genc_id").head(n)
    used |= set(g.genc_id); pick.append(g)
smp = pd.concat(pick).sample(frac=1, random_state=args.seed + 1).reset_index(drop=True)   # shuffle strata together
smp["review_id"] = [f"R{i + 1:03d}" for i in range(len(smp))]
smp["hours_from_t0"] = smp.hours_from_t0.round(1)

smp[["review_id", "ct_name", "hours_from_t0", "report"]].to_csv(RDIR / "postop_review_sample.csv", index=False)
smp[["review_id", "genc_id", "stratum", "rule_postop_words", "rule_old_only", "rule_postop_final"]].to_csv(
    RDIR / "postop_review_key.csv", index=False)
sizes = c.stratum.value_counts().rename("reports_in_window").to_frame()
sizes["sampled"] = smp.stratum.value_counts()
sizes.to_csv(RDIR / "postop_review_strata.csv")
print(sizes.to_string())
print(f"\nSaved in {RDIR}:\n  postop_review_sample.csv  ({len(smp)} reports, rule answer hidden) -> open in app.R"
      f"\n  postop_review_key.csv     (do NOT open until you have labelled everything)\n  postop_review_strata.csv")
