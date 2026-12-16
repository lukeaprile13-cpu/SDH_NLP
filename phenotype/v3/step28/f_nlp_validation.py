# =====================================================================
# STEP 28 F - NLP VALIDATION, ONE CT VARIABLE AT A TIME (plan analysis 1)
#   python f_nlp_validation.py --template     writes an empty reference sheet with the expected layout
#   python f_nlp_validation.py                runs the validation
# Input (in OUT): nlp_validation_reference.csv, one row per report x variable:
#   pid, variable, reviewer_1, reviewer_2, adjudicated
#   values in the STEP 8 coding (thickness_level 0-3, mass_effect_level 0-3, fracture_level 0-3, laterality /
#   acuity words as in step 8, yes / no for the rest). The NLP value is read from step8_clustering_inputs.
# Reported per variable:
#   1. agreement between the two reviewers BEFORE adjudication (kappa; weighted kappa for ordinal variables)
#   2. NLP vs the adjudicated reference:
#      binary   - sensitivity, specificity, PPV, NPV (Wilson 95% CI), F1, kappa (bootstrap 95% CI)
#      ordinal  - quadratic-weighted kappa (bootstrap 95% CI), recall and PPV per category, confusion matrix
#      nominal  - kappa (bootstrap 95% CI), recall and PPV per category, confusion matrix
#   3. decision against the criteria below (all criteria for the variable's type must be met; categories with fewer
#      than 20 reference reports are reported but not judged). A variable whose reviewers disagree
#      (inter-rater kappa < 0.60) is flagged "reference unreliable" and judged with that caveat.
# CRITERIA: proposed - confirm with the supervisors BEFORE running on the real reference, then do not change.
# A failing variable is dropped (or replaced by its ICD code where one exists) and the model refitted (b_refits.py
# drop_<variable>); the paper reports both.
# =====================================================================
import sys
import numpy as np, pandas as pd
from sklearn.metrics import cohen_kappa_score
from common import *

TYPES = {"thickness_level": "ordinal", "mass_effect_level": "ordinal", "fracture_level": "ordinal",
         "laterality": "nominal", "acuity": "nominal",
         "sah": "binary", "brain_bleed_or_contusion": "binary", "ivh": "binary", "parafalcine_sdh": "binary",
         "tentorial_sdh": "binary", "brain_background": "binary"}
HIGH = {"thickness_level", "mass_effect_level", "acuity", "sah", "brain_bleed_or_contusion", "laterality"}
CRITERIA = {   # (high importance, other)
    "binary":  ({"sensitivity": .85, "specificity": .90, "kappa": .75}, {"sensitivity": .75, "specificity": .90, "kappa": .65}),
    "ordinal": ({"weighted kappa": .80, "recall each category": .70}, {"weighted kappa": .70, "recall each category": .60}),
    "nominal": ({"kappa": .75, "recall each category": .70}, {"kappa": .65, "recall each category": .60}),
}
MIN_CAT = 20
REFFILE = OUT / "nlp_validation_reference.csv"

if "--template" in sys.argv:
    pd.DataFrame([{"pid": "<patient id>", "variable": v, "reviewer_1": "", "reviewer_2": "", "adjudicated": ""}
                  for v in TYPES]).to_csv(OUT / "nlp_validation_reference_TEMPLATE.csv", index=False)
    print("saved: nlp_validation_reference_TEMPLATE.csv (one block of 11 rows per report)")
    sys.exit()
if not REFFILE.exists():
    print(f"{REFFILE.name} not found. Run with --template for the layout."); sys.exit()

ref = pd.read_csv(REFFILE, dtype=str)
ref["pid"] = ref.pid.astype(str)
x8 = read("step8_clustering_inputs", ["pid"] + list(TYPES))
print(f"Reference rows: {len(ref):,} | reports: {ref.pid.nunique():,} | found in step 8: "
      f"{ref.pid.drop_duplicates().isin(set(x8.pid)).sum():,}")

def norm(v):
    v = pd.Series(v).astype(str).str.strip().str.lower()
    return v.str.replace(r"\.0$", "", regex=True).replace({"nan": np.nan, "": np.nan, "none": np.nan})

def boot_ci(fn, a, b, n=1000, seed=1):
    rng = np.random.default_rng(seed); vals = []
    for _ in range(n):
        i = rng.integers(0, len(a), len(a))
        try: vals.append(fn(a[i], b[i]))
        except Exception: pass
    vals = np.array([v for v in vals if np.isfinite(v)])
    return (np.quantile(vals, .025), np.quantile(vals, .975)) if len(vals) else (np.nan, np.nan)

def ci_str(est, lo, hi, d=2):
    return f"{est:.{d}f} ({lo:.{d}f}-{hi:.{d}f})" if np.isfinite(est) else "-"

ROWS, CONF = [], []
for var, kind in TYPES.items():
    r = ref[ref.variable == var]
    if r.empty: continue
    d = r.merge(x8[["pid", var]], on="pid", how="inner")
    nlp, adj, r1, r2 = norm(d[var]), norm(d.adjudicated), norm(d.reviewer_1), norm(d.reviewer_2)
    ok = adj.notna() & nlp.notna()
    nlp, adj = nlp[ok].values.astype(object), adj[ok].values.astype(object)
    both = r1.notna() & r2.notna()
    wt = "quadratic" if kind == "ordinal" else None
    if kind == "ordinal":
        to_i = lambda a: pd.to_numeric(pd.Series(a), errors="coerce").values
        ia, ib = to_i(r1[both]), to_i(r2[both])
        irr = cohen_kappa_score(ia, ib, weights=wt) if both.sum() > 10 else np.nan
    else:
        irr = cohen_kappa_score(r1[both], r2[both]) if both.sum() > 10 else np.nan
    crit = CRITERIA[kind][0 if var in HIGH else 1]
    row = {"variable": var, "type": kind, "importance": "high" if var in HIGH else "other", "reports": int(ok.sum()),
           "reviewer agreement (kappa, before adjudication)": round(irr, 2) if np.isfinite(irr) else "-",
           "raw agreement NLP vs reference": f"{100 * (nlp == adj).mean():.0f}%"}
    checks = {}
    if kind == "binary":
        yp, yr = nlp == "yes", adj == "yes"
        tp, fp, fn, tn = (yp & yr).sum(), (yp & ~yr).sum(), (~yp & yr).sum(), (~yp & ~yr).sum()
        for nm, k_, n_ in [("sensitivity", tp, tp + fn), ("specificity", tn, tn + fp), ("PPV", tp, tp + fp), ("NPV", tn, tn + fn)]:
            est = k_ / n_ if n_ else np.nan; lo, hi = wilson(k_, n_)
            row[nm] = ci_str(est, lo, hi); checks[nm] = est
        f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else np.nan
        kap = cohen_kappa_score(nlp, adj)
        row["F1"] = ci_str(f1, *boot_ci(lambda a, b: 2 * ((a == "yes") & (b == "yes")).sum() /
                                        max(1, (a == "yes").sum() + (b == "yes").sum()), nlp, adj))
        row["kappa"] = ci_str(kap, *boot_ci(cohen_kappa_score, nlp, adj)); checks["kappa"] = kap
        row["reference positives"] = hide(yr.sum())
    else:
        if kind == "ordinal":
            a_, b_ = pd.to_numeric(pd.Series(nlp)).values, pd.to_numeric(pd.Series(adj)).values
            kap = cohen_kappa_score(a_, b_, weights="quadratic")
            row["weighted kappa"] = ci_str(kap, *boot_ci(lambda p, q: cohen_kappa_score(p, q, weights="quadratic"), a_, b_))
            checks["weighted kappa"] = kap
        else:
            kap = cohen_kappa_score(nlp, adj)
            row["kappa"] = ci_str(kap, *boot_ci(cohen_kappa_score, nlp, adj)); checks["kappa"] = kap
        cats = sorted(set(adj) | set(nlp), key=str)
        rec = []
        for c in cats:
            n_ref, n_nlp, hit = (adj == c).sum(), (nlp == c).sum(), ((adj == c) & (nlp == c)).sum()
            rcl = hit / n_ref if n_ref else np.nan; ppv = hit / n_nlp if n_nlp else np.nan
            row[f"recall / PPV [{c}]"] = ("- / - (ref n=0)" if not n_ref else "<6 correct (ref n=" + hide(n_ref) + ")"
                                          if 0 < hit < 6 else f"{rcl:.2f} / {ppv:.2f} (ref n={hide(n_ref)})")
            if n_ref >= MIN_CAT: rec.append(rcl)
        checks["recall each category"] = min(rec) if rec else np.nan
        cm = pd.crosstab(pd.Series(adj, name="reference"), pd.Series(nlp, name="NLP"))
        def cell_row(r):                                  # a row with a <6 cell: other cells rounded to 5
            sm = any(0 < v < 6 for v in r)
            return r.map(lambda v: "<6" if 0 < v < 6 else (str(5 * round(v / 5)) if sm and v else str(v)))
        cm = cm.apply(cell_row, axis=1)
        CONF.append((var, cm))
    fails = [f"{k_} {checks.get(k_, np.nan):.2f} < {v:.2f}" for k_, v in crit.items()
             if not (np.isfinite(checks.get(k_, np.nan)) and checks[k_] >= v)]
    row["criteria"] = ", ".join(f"{k_} >= {v}" for k_, v in crit.items())
    row["decision"] = "PASS" if not fails else "FAIL: " + "; ".join(fails)
    if np.isfinite(irr) and irr < .6: row["decision"] += "  [reference unreliable: reviewers disagree]"
    ROWS.append(row)

tab = pd.DataFrame(ROWS)
header("NLP vs adjudicated reference, per CT variable")
for _, r in tab.iterrows():
    print(f"\n{r.variable} ({r.type}, {r.importance} importance)")
    for k_, v in r.items():
        if k_ not in ("variable", "type", "importance") and pd.notna(v): print(f"    {k_:50s} {v}")
save(tab, "1_nlp_validation")
for var, cm in CONF:
    print(f"\nConfusion matrix: {var} (rows = reference, columns = NLP)")
    print(cm.to_string())
with open(OUT / "step28_1_nlp_confusion.txt", "w") as fh:
    for var, cm in CONF: fh.write(f"{var}\n{cm.to_string()}\n\n")
print("\n  saved: step28_1_nlp_confusion.txt")
failed = tab[tab.decision.str.startswith("FAIL")].variable.tolist()
if failed:
    print("\nVariables that fail: " + ", ".join(failed) + "\nNext: python b_refits.py " +
          " ".join(f"drop_{v}" for v in failed) + "   (and the final model without them)")
else:
    print("\nAll CT variables pass.")
