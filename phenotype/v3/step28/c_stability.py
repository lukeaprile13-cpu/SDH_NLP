# =====================================================================
# STEP 28 C - MODEL SELECTION, STABILITY, FROZEN TEMPORAL VALIDATION, SUB-GROUP STABILITY  (the slow script)
#   python c_stability.py              all parts
#   python c_stability.py 2a 5         only some parts
# Rehearsal mode (default) uses 10 starts / 10 bootstrap samples to test the code.
# Final run: STEP28_MODE=final python c_stability.py   (50 starts, 100 bootstrap samples; run overnight,
#   STEP28_JOBS = number of CPU cores to use)
# Parts:
#   2a  K = 1 to 8: every start fitted separately -> best log-likelihood, share of starts reaching it (within 1
#       log-likelihood unit), BIC, AIC, SABIC, entropy, smallest class, mean posterior per class.
#       For K = 4: the distinct solutions the starts reached, how often, and their agreement with the current phenotypes.
#   2b  bootstrap stability: B samples WITH replacement, each refit (STARTS) and applied to the full cohort;
#       groups matched to the current phenotypes by overlap; ARI, Jaccard and prevalence per phenotype
#       reported as median (2.5th - 97.5th percentile).
#   5   frozen temporal validation: derive on 2015-2019 (labs scaled on the derivation patients), FREEZE, assign
#       2020-2024 patients without refitting; compare with a fresh fit on 2020-2024 and with the current phenotypes;
#       death ORs in 2020-2024 by frozen phenotype.
#   12  multimorbid sub-groups: bootstrap the second-level model (labs re-standardized within the group, as step 14),
#       Jaccard per sub-group; full profile with death % and 95% CI.  Exploratory.
# =====================================================================
import sys
import numpy as np, pandas as pd
from sklearn.metrics import adjusted_rand_score
from common import *

PARTS = set(sys.argv[1:]) or {"2a", "2b", "5", "12"}
B = 100 if FINAL else 10
x = load_inputs()
lab = main_labels()
x = x.merge(lab[["pid", "phenotype", "subgroup"]], on="pid", how="inner").reset_index(drop=True)
t = outcome_table()
x = x.merge(t[["pid", "age", "female", "died", "hospital", "year"]], on="pid", how="left")
data, desc = encode(x)
print(f"Clustered cohort: {len(x):,} | mode {MODE} | {STARTS} starts | B = {B} | {JOBS} parallel jobs")


def stats_of(m, d, k):
    n = len(d); post = m.predict_proba(d); ll = loglik(m, d); p = m.n_parameters
    cls = post.argmax(axis=1); sizes = np.bincount(cls, minlength=k)
    ent = 1 + (post * np.log(post + 1e-12)).sum() / (n * np.log(k)) if k > 1 else np.nan
    mp = [post[cls == j, j].mean() for j in range(k) if (cls == j).any()]
    return {"classes": k, "log-likelihood": round(ll, 1), "parameters": p, "AIC": round(-2 * ll + 2 * p),
            "BIC": round(-2 * ll + p * np.log(n)), "SABIC": round(-2 * ll + p * np.log((n + 2) / 24)),
            "entropy": round(ent, 3) if k > 1 else np.nan, "smallest class %": round(100 * sizes.min() / n, 1),
            "mean posterior per class": " / ".join(f"{v:.2f}" for v in sorted(mp, reverse=True))}


# =========================================================================================================
if "2a" in PARTS:
    header(f"PART 2a. Model selection, K = 1 to 8, {STARTS} separate starts each")
    def one(args):
        k, seed = args
        try:
            m = fit(data, desc, k=k, starts=1, seed=seed)
            return k, seed, loglik(m, data), (m.predict(data) if k == K else None)
        except Exception as e:
            return k, seed, np.nan, None
    res = parallel(one, [(k, s) for k in range(1, 9) for s in range(1, STARTS + 1)])
    R = pd.DataFrame([(k, s, ll) for k, s, ll, _ in res], columns=["K", "seed", "ll"])
    rows = []
    for k in range(1, 9):
        r = R[R.K == k].dropna()
        if r.empty: continue
        best = r.loc[r.ll.idxmax()]
        m = fit(data, desc, k=k, starts=1, seed=int(best.seed))
        row = stats_of(m, data, k)
        row["starts"] = len(r)
        row["starts reaching best (within 1 LL)"] = f"{100 * (r.ll >= best.ll - 1).mean():.0f}%"
        rows.append(row)
        print(f"  K={k}: best LL {best.ll:,.1f}, reached by {row['starts reaching best (within 1 LL)']} of starts", flush=True)
    sel = pd.DataFrame(rows)
    print(sel.to_string(index=False))
    save(sel, "2a_model_selection")
    # K = 4: the distinct solutions the starts reached
    sol = [(s, ll, lab_) for k, s, ll, lab_ in res if k == K and lab_ is not None]
    if sol:
        best_ll = max(ll for _, ll, _ in sol)
        d = pd.DataFrame({"seed": [s for s, _, _ in sol], "ll": [ll for _, ll, _ in sol],
                          "ARI vs current": [adjusted_rand_score(x.phenotype, l) for _, _, l in sol]})
        d["solution (LL rounded)"] = d.ll.round(0)
        s4 = d.groupby("solution (LL rounded)").agg(starts=("seed", "size"), ARI_vs_current=("ARI vs current", "median"))
        s4 = s4.sort_index(ascending=False).reset_index()
        s4["LL below best"] = (s4["solution (LL rounded)"].max() - s4["solution (LL rounded)"]).round(0)
        s4["share of starts"] = (100 * s4.starts / s4.starts.sum()).round(0).astype(int).astype(str) + "%"
        print(f"\nK = 4: solutions reached by the {len(d)} starts (best first). ARI vs current phenotypes:")
        print(s4.to_string(index=False))
        save(s4, "2a_k4_solutions")


# =========================================================================================================
if "2b" in PARTS:
    header(f"PART 2b. Bootstrap stability: {B} samples with replacement, {STARTS} starts each")
    def boot(b):
        rng = np.random.default_rng(1000 + b)
        idx = rng.integers(0, len(x), len(x))
        g = x.iloc[idx].reset_index(drop=True)
        try:
            d_b, desc_b = encode(g)
            m = fit(d_b, desc_b, seed=b)
            full, _ = encode(x, ref=g)                       # apply to every patient, labs scaled as in the sample
            lab_ = m.predict(full)
        except Exception as e:
            return {"sample": b, "error": f"{type(e).__name__}: {str(e)[:80]}"}
        nm = match_to(x.phenotype.values, lab_)
        out = {"sample": b, "log-likelihood (own sample)": round(loglik(m, d_b), 1), **agreement(x.phenotype.values, nm)}
        for p in ORDER: out[f"share {SHORT[p]}"] = (nm == p).mean()
        return out
    bs = pd.DataFrame(parallel(boot, range(B)))
    save(bs, "2b_bootstrap_samples")
    ok = bs.drop(columns=[c for c in ["error"] if c in bs.columns]).dropna(subset=["ARI"])
    print(f"Samples that fitted: {len(ok)} of {B}")
    summ = []
    for c in ["ARI"] + [f"Jaccard {SHORT[p]}" for p in ORDER] + [f"share {SHORT[p]}" for p in ORDER]:
        v = ok[c].astype(float)
        summ.append({"measure": c, "median": round(v.median(), 3), "2.5th": round(v.quantile(.025), 3),
                     "97.5th": round(v.quantile(.975), 3), "share of samples >= 0.75": f"{100 * (v >= .75).mean():.0f}%"
                     if c.startswith(("ARI", "Jaccard")) else ""})
    summ = pd.DataFrame(summ)
    for p in ORDER:
        summ.loc[summ.measure == f"share {SHORT[p]}", "current"] = round((x.phenotype == p).mean(), 3)
    print(summ.to_string(index=False))
    print("\nPre-specified reading: a phenotype is stable if its median Jaccard >= 0.75. If a phenotype is unstable, the"
          "\nsamples where it dissolves are kept in step28_2b_bootstrap_samples.csv for the alternative-solution check.")
    save(summ, "2b_bootstrap_summary")


# =========================================================================================================
if "5" in PARTS:
    header("PART 5. Frozen temporal validation: derive 2015-2019, apply unchanged to 2020-2024")
    der = x[x.year <= 2019].reset_index(drop=True); val = x[x.year >= 2020].reset_index(drop=True)
    print(f"Derivation {len(der):,} | validation {len(val):,}")
    d_der, desc_der = encode(der)
    m_der = fit(d_der, desc_der, seed=2019)
    lab_der = m_der.predict(d_der)
    nm_der = name_by_rule(der, lab_der)                          # names from the derivation profiles only
    d_val, _ = encode(val, ref=der)                              # labs scaled with DERIVATION means / SDs
    lab_val = m_der.predict(d_val); post_val = m_der.predict_proba(d_val)
    frozen = np.array([nm_der[l] for l in lab_val], dtype=object)
    d_fr, desc_fr = encode(val)
    m_fr = fit(d_fr, desc_fr, seed=2024)
    lab_fr = m_fr.predict(d_fr); nm_fr = name_by_rule(val, lab_fr)
    fresh = np.array([nm_fr[l] for l in lab_fr], dtype=object)
    rows = []
    for p in ORDER:
        rows.append({"phenotype": SHORT[p], "derivation share": f"{100 * np.mean([nm_der[l] == p for l in lab_der]):.1f}%",
                     "validation share (frozen)": f"{100 * (frozen == p).mean():.1f}%",
                     "validation share (fresh fit)": f"{100 * (fresh == p).mean():.1f}%",
                     "mean posterior (frozen)": round(post_val.max(axis=1)[frozen == p].mean(), 2) if (frozen == p).any() else np.nan,
                     "Jaccard frozen vs fresh": round(jaccard(frozen, fresh, p), 2),
                     "Jaccard frozen vs current": round(jaccard(frozen, val.phenotype.values, p), 2)})
    tab = pd.DataFrame(rows)
    print(tab.to_string(index=False))
    print(f"ARI frozen vs fresh {adjusted_rand_score(frozen, fresh):.2f} | frozen vs current "
          f"{adjusted_rand_score(frozen, val.phenotype):.2f} | mean posterior (frozen) {post_val.max(axis=1).mean():.2f}")
    v2 = val.assign(frozen=frozen)
    o_fr = or_table(v2, "frozen", "died", "age + female", "5 temporal (frozen labels, 2020-2024)")
    o_cu = or_table(v2, "phenotype", "died", "age + female")
    print("Death OR vs older large in 2020-2024 (age + sex): frozen labels | current labels")
    for p in ORDER[1:]:
        print(f"  {SHORT[p]:12s} {o_fr.get(p, '-'):>20s} | {o_cu.get(p, '-')}")
    tab["death OR frozen"] = [o_fr.get(p, "ref" if p == REF else "-") for p in ORDER]
    tab["death OR current"] = [o_cu.get(p, "ref" if p == REF else "-") for p in ORDER]
    print("Descriptive benchmarks (not a pass/fail test): shares within 5 points, mean posterior >= 0.8, ORs same direction.")
    save(tab, "5_temporal_frozen")


# =========================================================================================================
if "12" in PARTS:
    header(f"PART 12. Multimorbid sub-groups: bootstrap of the second-level model ({B} samples) and full profile")
    mm = x[x.phenotype == "multimorbid"].reset_index(drop=True)
    sub = mm.subgroup.astype(str).values
    SUBS = [s for s in ["kidney / diabetes", "anticoagulated", "low platelets / marrow", "trauma coagulopathy"]
            if s in set(sub)]
    if len(SUBS) < 2:
        print("No sub-groups found (step 14 / 14c)."); SUBS = []
    def boot_sub(b):
        rng = np.random.default_rng(5000 + b)
        g = mm.iloc[rng.integers(0, len(mm), len(mm))].reset_index(drop=True)
        try:
            d_b, desc_b = encode(g)                      # labs standardized within the multimorbid sample
            m = fit(d_b, desc_b, k=len(SUBS), seed=b)
            full, _ = encode(mm, ref=g)
            nm = match_to(sub, m.predict(full))
        except Exception as e:
            return {"sample": b}
        return {"sample": b, **{f"Jaccard {s}": jaccard(sub, nm, s) for s in SUBS}}
    if SUBS:
        bs = pd.DataFrame(parallel(boot_sub, range(B)))
        rows = []
        for s in SUBS:
            v = bs[f"Jaccard {s}"].astype(float).dropna()
            g = mm[sub == s]; k_ = int(g.died.sum()); lo, hi = wilson(k_, len(g))
            rows.append({"sub-group": s, "patients": hide(len(g)),
                         "Jaccard median (2.5-97.5)": f"{v.median():.2f} ({v.quantile(.025):.2f}-{v.quantile(.975):.2f})",
                         "stable (median >= 0.75)": "yes" if v.median() >= .75 else "NO - not interpreted clinically",
                         "died % (95% CI)": "<6" if 0 < k_ < 6 else f"{100 * k_ / len(g):.0f}% ({100 * lo:.0f}-{100 * hi:.0f})",
                         "age": med(g.age, 0), "female": pct(g.female == 1),
                         **{c: med(g[c], 2 if c in ("inr", "lymphocytes") else 1) for c in LABS},
                         "Charlson 3+": pct(g.charlson_group == "3+"), "thick >= 10 mm": pct(num(g.thickness_level) >= 2),
                         "mass effect 2-3": pct(num(g.mass_effect_level) >= 2), "SAH": pct(g.sah == "yes"),
                         "contusion": pct(g.brain_bleed_or_contusion == "yes"), "fracture": pct(num(g.fracture_level) >= 2),
                         "acute": pct(g.acuity == "acute")})
        tab = pd.DataFrame(rows)
        print(tab.T.to_string(header=False))
        save(tab, "12_subgroup_stability")

save_master("c")
print("\nDone.")
