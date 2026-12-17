# =====================================================================
# POST-OP CT REVIEW - 3. SCORE THE RULE AGAINST YOUR LABELS   (run on GEMINI after labelling)
# Reference = your answer to question 1 ("unsure" left out, and counted).
# Rule      = rule_postop_words (the report's words; what step 2c decides from text).
# Weighted  = each stratum weighted by its size in the full set of reports (undoes the over-sampling).
# Also: how the rule handled OLD-surgery-only reports (stratum B) and planning scans (question 3).
# Counts under 6 are shown as "<6". Output: postop_review_results.csv (aggregate only).
# =====================================================================
import argparse
from pathlib import Path
import numpy as np, pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="/mnt/nfs/home/sdh_endotypes/sdh_phenotype_outputv2")
ap.add_argument("--reviewer", default=None, help="initials; default = the only labels file")
args, _ = ap.parse_known_args()
RDIR = Path(args.out) / "postop_review"

files = sorted(RDIR.glob("postop_review_labels_*.csv"))
if args.reviewer:
    files = [RDIR / f"postop_review_labels_{args.reviewer.upper()}.csv"]
assert files, "no labels file yet - label in app.R first"
if len(files) > 1 and not args.reviewer:
    print("several reviewers found, using the first; pass --reviewer XX:", [f.name for f in files])
lab = pd.read_csv(files[0])
key = pd.read_csv(RDIR / "postop_review_key.csv")
size = pd.read_csv(RDIR / "postop_review_strata.csv", index_col=0)["reports_in_window"]
d = key.merge(lab, on="review_id", how="inner")
hide = lambda n: "<6" if 0 < n < 6 else f"{n:,}"

def wilson(k, n, z=1.96):
    if n == 0: return (np.nan, np.nan, np.nan)
    p = k / n; den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den; half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return p, mid - half, mid + half

print(f"labelled {len(d)} of {len(key)} sampled reports | unsure on Q1: {hide(int((d.postop == 'unsure').sum()))}")
x = d[d.postop.isin(["yes", "no"])].copy()
x["truth"] = x.postop.eq("yes"); x["rule"] = x.rule_postop_words.astype(bool)

rows = []
def add(name, k, n, weighted=None):
    p, lo, hi = wilson(k, n)
    rows.append({"measure": name, "count": f"{hide(k)} / {hide(n)}",
                 "estimate": "-" if n == 0 else f"{100 * p:.0f}% ({100 * lo:.0f}-{100 * hi:.0f})",
                 "weighted to all reports": "-" if weighted is None or np.isnan(weighted) else f"{100 * weighted:.0f}%"})

# weights: stratum size / sampled-and-labelled in stratum
nlab = x.stratum.value_counts()
x["w"] = x.stratum.map(size / nlab)
def wrate(num, den):
    return (x.w * num).sum() / (x.w * den).sum() if (x.w * den).sum() > 0 else np.nan

tp, fn = int((x.truth & x.rule).sum()), int((x.truth & ~x.rule).sum())
tn, fp = int((~x.truth & ~x.rule).sum()), int((~x.truth & x.rule).sum())
add("sensitivity (post-op scans the rule caught)", tp, tp + fn, wrate(x.truth & x.rule, x.truth))
add("specificity (pre-op scans the rule kept)", tn, tn + fp, wrate(~x.truth & ~x.rule, ~x.truth))
add("PPV (rule says post-op and it is)", tp, tp + fp, wrate(x.truth & x.rule, x.rule))
add("NPV (rule says pre-op and it is)  <- the one that protects the clustering", tn, tn + fn,
    wrate(~x.truth & ~x.rule, ~x.rule))
add("raw agreement", tp + tn, len(x), wrate(x.truth == x.rule, pd.Series(True, index=x.index)))

b = x[x.stratum.str.startswith("B")]
add("OLD-surgery-only reports truly not post-op (stratum B)", int((~b.truth).sum()), len(b))
pl = x[x.planning.eq("yes")]
add("planning scans: rule kept as pre-op", int((~pl.rule).sum()), len(pl))
add("planning scans: truly pre-op (your Q1)", int((~pl.truth).sum()), len(pl))

res = pd.DataFrame(rows)
pd.set_option("display.width", 200)
print("\n" + res.to_string(index=False))

print("\nBy stratum (rule vs you):")
st = x.groupby("stratum").apply(lambda g: pd.Series({
    "labelled": hide(len(g)), "you: post-op": hide(int(g.truth.sum())),
    "rule wrong": hide(int((g.truth != g.rule).sum()))}))
print(st.to_string())
res.to_csv(RDIR / "postop_review_results.csv", index=False)

# the misses, by review_id, so you can re-read them in the app (no text printed here)
miss = x[x.truth != x.rule][["review_id", "stratum", "rule", "truth", "planning", "note"]]
miss.to_csv(RDIR / "postop_review_disagreements.csv", index=False)
print(f"\nSaved: postop_review_results.csv, postop_review_disagreements.csv ({hide(len(miss))} to re-read; stays on GEMINI)")
