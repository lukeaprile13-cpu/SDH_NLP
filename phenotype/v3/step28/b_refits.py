# =====================================================================
# STEP 28 B - SENSITIVITY REFITS (each refit = K = 4, STARTS random starts; rehearsal 10, final 50)
#   python b_refits.py                    the standard set (below)
#   python b_refits.py dropone            + drop each of the 22 inputs in turn (22 more fits)
#   python b_refits.py acute chronic      only the named variants
# Every refit is compared with the current phenotypes ON THE SAME PATIENTS:
#   ARI and Jaccard per phenotype (groups matched one-to-one by overlap, no outcomes used),
#   whether the profile-based naming rule gives the same names, and the death ORs (age + sex) side by side.
# Variants (plan numbers):
#   main_check   same inputs, new seed: how much a refit alone moves (the noise floor for every comparison)
#   baseline24   (4)  CT and labs within 24 h, no transfer-hospital values, labs before reversal/TXA/blood (run A 4a first)
#   not_tested   (6)  + "tested yes/no" for INR, aPTT and glucose (missingness allowed to carry information)
#   labs_only    (Q29) 10 labs + Charlson          ct_only (Q29) 11 CT features
#   no_inr / no_aptt / no_inr_aptt (Q29)
#   acute / chronic (10) refit inside acute SDH, and inside chronic + acute-on-chronic SDH (transportability:
#                    identical groups are NOT required; the profiles and death ORs are compared)
#   thick_mm     (13) thickness as a number (log mm, missing when not reported) instead of the 4 levels
# Output: step28_refits.csv (agreement + ORs), step28_refit_profiles.csv (profile of each refit group)
# =====================================================================
import sys
import numpy as np, pandas as pd
from scipy import stats
from common import *

x = load_inputs()
lab = main_labels()
x = x.merge(lab[["pid", "phenotype"]], on="pid", how="inner").reset_index(drop=True)
t = outcome_table()
x = x.merge(t[["pid", "age", "female", "died"]], on="pid", how="left")
print(f"Clustered cohort: {len(x):,} | mode {MODE} | {STARTS} starts per refit | {JOBS} parallel jobs")

STANDARD = ["main_check", "baseline24", "not_tested", "labs_only", "ct_only", "no_inr", "no_aptt", "no_inr_aptt",
            "acute", "chronic", "thick_mm"]
args = sys.argv[1:]
RUN = [a for a in args if a != "dropone"] or STANDARD
if "dropone" in args:
    RUN = (RUN if [a for a in args if a != "dropone"] else STANDARD) + [f"drop_{c}" for c in LABS + CAT]


def variant(name):
    """returns (patients g, labs, cats, extra continuous inputs, note)"""
    g, labs, cats, extra, note = x.copy(), list(LABS), list(CAT), {}, ""
    if name == "baseline24":
        fr = OUT / "step28_baseline_restriction.parquet"
        if not fr.exists(): return None
        k = pd.read_parquet(fr).astype({"pid": str}).set_index("pid").reindex(g.pid)
        keep = k.ct_within_24h.fillna(False).astype(bool).values
        for c in LABS:
            g.loc[~k[f"keep_{c}"].fillna(False).astype(bool).values, c] = np.nan
        g = g[keep].reset_index(drop=True)
        note = "CT <= 24 h; labs <= 24 h, not from transfer, before first reversal/TXA/blood product"
    elif name == "not_tested":
        for c in ["inr", "aptt", "glucose"]:
            g[f"{c}_tested"] = np.where(pd.isna(num(g[c])), "no", "yes"); cats.append(f"{c}_tested")
        note = "tested yes/no added for INR, aPTT, glucose"
    elif name == "labs_only": cats = ["charlson_group"]
    elif name == "ct_only": labs = []; cats = list(CT)
    elif name == "no_inr": labs.remove("inr")
    elif name == "no_aptt": labs.remove("aptt")
    elif name == "no_inr_aptt": labs.remove("inr"); labs.remove("aptt")
    elif name == "acute":
        g = g[g.acuity == "acute"].reset_index(drop=True); cats.remove("acuity")
    elif name == "chronic":
        g = g[g.acuity.isin(["chronic", "acute on chronic (same collection)"])].reset_index(drop=True)
        note = "chronic + acute on chronic"
    elif name == "thick_mm":
        mm = g.pid.map(thickness_mm())
        v = np.log1p(mm); extra["thickness_log_mm"] = (v - v.mean()) / v.std()
        cats.remove("thickness_level")
        note = f"thickness reported in mm: {npct(mm.notna())}; others missing (FIML)"
    elif name.startswith("drop_"):
        c = name[5:]
        if c in labs: labs.remove(c)
        elif c in cats: cats.remove(c)
    return g, labs, cats, extra, note


def separation(g, labels, labs, cats):
    """mean eta-squared of the labs and mean Cramer's V of the CT features across the refit groups"""
    lab_s, ct_s = [], []
    X = std_labs(g, labs=[c for c in LABS if c in g.columns])
    for c in labs:
        v = X[c]; ok = v.notna().values
        if ok.sum() < 10: continue
        df = pd.DataFrame({"v": v[ok].values, "l": np.asarray(labels)[ok]})
        ss_b = df.groupby("l").v.agg(lambda s: len(s) * (s.mean() - df.v.mean()) ** 2).sum()
        lab_s.append(ss_b / ((df.v - df.v.mean()) ** 2).sum())
    for c in [c for c in cats if c in CT]:
        tab = pd.crosstab(g[c].values, np.asarray(labels))
        if min(tab.shape) < 2: continue
        ct_s.append(np.sqrt(stats.chi2_contingency(tab)[0] / (tab.values.sum() * (min(tab.shape) - 1))))
    return (np.mean(lab_s) if lab_s else np.nan), (np.mean(ct_s) if ct_s else np.nan)


def profile(g, names_, variant_name):
    rows = []
    for p in ORDER + ["unmatched"]:
        m = np.asarray(names_) == p
        if not m.any(): continue
        s = g[m]
        rows.append({"variant": variant_name, "group": SHORT.get(p, p), "patients": hide(m.sum()),
                     "share": f"{100 * m.mean():.0f}%", "age": med(s.age, 0), "SAH": pct(s.sah == "yes"),
                     "thick >= 10 mm": pct(num(s.thickness_level) >= 2), "RDW": med(s.rdw),
                     "INR": med(s.inr, 2), "Charlson 3+": pct(s.charlson_group == "3+"), "died": pct(s.died)})
    return rows


# Q31: do the naming rules give back the current names? (old rule = step 14c, new rule = thickness >= 10 mm)
header("Q31. Naming rules applied to the current phenotypes (should return each name unchanged)")
for rule in ["old", "new"]:
    mp = name_by_rule(x, x.phenotype.values, rule)
    ok = all(k_ == v for k_, v in mp.items())
    print(f"  {rule} rule: {'same names' if ok else 'DIFFERENT: ' + str({SHORT.get(k_, k_): SHORT.get(v, v) for k_, v in mp.items()})}")


def run_one(name):
    """fit one variant; returns (printed lines, summary row, profile rows, master records)"""
    v = variant(name)
    if v is None:
        return [f"\n[{name}] skipped: run a_cohort_checks.py 4a first"], None, [], []
    g, labs, cats, extra, note = v
    MASTER.clear()
    out = ["\n" + "=" * 100, f"REFIT: {name}  ({len(g):,} patients; {len(labs)} labs, {len(cats)} categories"
           f"{', + ' + ', '.join(extra) if extra else ''}){'  - ' + note if note else ''}", "=" * 100]
    try:
        data, desc = encode(g, labs, cats, extra_cont=extra)
        m = fit(data, desc, seed=2028)
    except Exception as e:
        return out + [f"  fit failed: {type(e).__name__}: {str(e)[:200]}"], None, [], []
    labels = m.predict(data)
    post = m.predict_proba(data).max(axis=1)
    matched = match_to(g.phenotype.values, labels)
    rule = name_by_rule(g, labels, "new")
    rule_names = np.array([rule[l] for l in labels], dtype=object)
    ag = agreement(g.phenotype.values, matched)
    same_rule = (rule_names == matched).mean()
    sep_lab, sep_ct = separation(g, labels, labs, cats)
    ref_or = or_table(g, "phenotype", "died", "age + female")
    new_or = or_table(g.assign(refit=matched), "refit", "died", "age + female", f"refit {name}")
    out.append(f"  ARI vs current phenotypes {ag['ARI']:.2f} | " +
               " | ".join(f"Jaccard {SHORT[p]} {ag['Jaccard ' + SHORT[p]]:.2f}" for p in ORDER))
    out.append(f"  naming rule gives the matched name for {100 * same_rule:.0f}% of patients | mean posterior "
               f"{post.mean():.2f} | separation: labs {sep_lab:.3f}, CT {sep_ct:.3f}")
    out.append("  death OR vs older large (age + sex):   current labels  |  refit labels")
    for p in ORDER[1:]:
        out.append(f"    {SHORT[p]:12s} {ref_or.get(p, '-'):>20s}  |  {new_or.get(p, '-')}")
    row = {"variant": name, "patients": len(g), "labs": len(labs), "categories": len(cats), "note": note,
           **{k_: round(v_, 3) for k_, v_ in ag.items()}, "rule = matched name": round(same_rule, 3),
           "mean posterior": round(post.mean(), 3), "separation labs": round(sep_lab, 3),
           "separation CT": round(sep_ct, 3),
           **{f"death OR {SHORT[p]} current": ref_or.get(p, "-") for p in ORDER[1:]},
           **{f"death OR {SHORT[p]} refit": new_or.get(p, "-") for p in ORDER[1:]}}
    return out, row, profile(g, matched, name), list(MASTER)


ROWS, PROF, MREC = [], [], []
for lines, row, prof, rec in parallel(run_one, RUN):        # variants fitted in parallel, printed in order
    print("\n".join(lines), flush=True)
    if row: ROWS.append(row)
    PROF += prof; MREC += rec
pd.DataFrame(ROWS).to_csv(OUT / "step28_refits.csv", index=False)
pd.DataFrame(PROF).to_csv(OUT / "step28_refit_profiles.csv", index=False)
MASTER[:] = MREC

header("SUMMARY")
if ROWS:
    s = pd.DataFrame(ROWS)
    cols = ["variant", "patients", "ARI"] + [f"Jaccard {SHORT[p]}" for p in ORDER] + ["rule = matched name",
                                                                                       "separation labs", "separation CT"]
    print(s[cols].to_string(index=False))
    print("\nRead against main_check (a plain refit): a variant is 'robust' if ARI >= 0.80 and the death ORs keep their"
          "\ndirection. labs_only vs ct_only: if both are clearly worse than the full model, the phenotypes need both blocks.")
    print("Profiles of every refit group: step28_refit_profiles.csv")
save_master("b")
print("\nDone.")
