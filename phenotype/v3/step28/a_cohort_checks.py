# =====================================================================
# STEP 28 A - COHORT CHECKS (no model refits; minutes)
#   python a_cohort_checks.py            run every part
#   python a_cohort_checks.py 3 6        run only some parts
# Parts (numbers follow the step 28 analysis plan):
#   3   included vs excluded: one primary reason per patient (hierarchy below), standardized differences
#   6   missing data: % missing per input and by phenotype, missingness patterns, tested vs untested outcomes
#   4a  baseline timing: were the clustering labs drawn before reversal / TXA / blood products? (per treatment type)
#       + saves the per-patient restriction flags used by the 24 h refit (b_refits.py baseline24)
#   9   hospital variation: phenotype share per hospital (anonymous), funnel limits, fixed vs random hospital effect
#   29  which inputs separate the phenotypes most (eta-squared for labs, Cramer's V for categories)
#   30  baseline CT choice: how often the chosen CT is not the earliest eligible one
#   32  small SDH group: isolated small SDH vs small SDH with another intracranial injury
# Privacy: aggregate output only; counts under 6 shown as "<6"; hospitals are never named (H01 = largest).
# =====================================================================
import re, sys
import numpy as np, pandas as pd
import pyarrow.parquet as pq
from scipy import stats
from common import *

PARTS = set(sys.argv[1:]) or {"3", "6", "4a", "9", "29", "30", "32"}
x = load_inputs()
lab = main_labels()
x = x.merge(lab[["pid", "phenotype", "prob"]], on="pid", how="inner")
t = outcome_table()
print(f"Clustered cohort: {len(x):,} patients | mode: {MODE}")


def smd_bin(a, b):
    a, b = pd.Series(a).dropna().astype(float), pd.Series(b).dropna().astype(float)
    if not len(a) or not len(b): return np.nan
    p1, p2 = a.mean(), b.mean(); s = np.sqrt((p1 * (1 - p1) + p2 * (1 - p2)) / 2)
    return (p1 - p2) / s if s > 0 else 0.0
def smd_cont(a, b):
    a, b = pd.Series(a).dropna().astype(float), pd.Series(b).dropna().astype(float)
    if len(a) < 2 or len(b) < 2: return np.nan
    s = np.sqrt((a.var() + b.var()) / 2)
    return (a.mean() - b.mean()) / s if s > 0 else 0.0


# =========================================================================================================
if "3" in PARTS:
    header("PART 3. Included vs excluded (all first-episode SDH patients)")
    # Hierarchy (each patient gets the FIRST reason that applies):
    #   1 no baseline head CT report  2 CT but no baseline lab  3 only a post-operative CT  4 no SDH described on CT
    link = read("step3_encounter_episodes")
    ep1 = link[link.episode_number == 1]
    enc_cols = pq.ParquetFile(OUT / "step1_encounters.parquet").schema_arrow.names
    agec = next((c for c in ["age", "age_at_admission"] if c in enc_cols), None)
    sexc = next((c for c in ["sex", "gender"] if c in enc_cols), None)
    enc = read("step1_encounters", ["genc_id", agec, sexc, "hospital_num", "time_zero", "dv_in_hospital_mortality_derived",
                                    "dv_icu_entry_derived"])
    ep1 = ep1.drop(columns=[c for c in enc.columns if c != "genc_id" and c in ep1.columns])   # step 1 wins
    e = ep1.merge(enc, on="genc_id", how="left")
    e["died"] = e.dv_in_hospital_mortality_derived.astype("boolean").fillna(False).astype(bool)
    e["icu"] = e.dv_icu_entry_derived.astype("boolean").fillna(False).astype(bool)
    first = e.sort_values("order_in_episode").groupby("pid").head(1).set_index("pid")
    g = e.groupby("pid")
    P = pd.DataFrame({"died": g.died.any(), "icu": g.icu.any()})
    if {"arrive", "leave"} <= set(e.columns):
        P["los"] = (g.leave.max() - g.arrive.min()).dt.total_seconds() / 86400
    def col(*names):                     # first column that exists (a merge can add _x / _y to shared names)
        for n in names:
            for c in (n, f"{n}_y", f"{n}_x"):
                if n and c in first.columns: return first[c].reindex(P.index)
        return pd.Series(np.nan, index=P.index)
    P["age"] = num(col(agec))
    P["female"] = (col(sexc).astype(str).str.upper().str[:1] == "F").astype(float) if sexc else np.nan
    P["hospital"] = col("hospital_num", "hospital_id", "hospital").astype(str)
    P["year"] = pd.to_datetime(col("time_zero", "arrive"), errors="coerce").dt.year
    if "from_transfer" in first.columns:
        P["transferred_in"] = first.from_transfer.reindex(P.index).astype("boolean").astype(float)
    P["death_24h"] = (P.died & (P.get("los", pd.Series(np.nan, index=P.index)) <= 1)).astype(float)
    fs = OUT / "step4c_surgery_flags_by_encounter.parquet"
    if fs.exists():
        s = read("step4c_surgery_flags_by_encounter", ["pid", "genc_id", "episode_number", "sdh_surgery_only"])
        if "pid" not in s.columns: s = s.merge(link[["genc_id", "pid", "episode_number"]], on="genc_id")
        s = s[s.episode_number == 1]
        P["surgery"] = s.groupby("pid").sdh_surgery_only.any().reindex(P.index).astype("boolean").astype(float)
    c3cols = pq.ParquetFile(OUT / "step3_clustering.parquet").schema_arrow.names
    c3 = read("step3_clustering", ["pid", "ct_postop" if "ct_postop" in c3cols else "report"]).set_index("pid")
    has_ct = c3.ct_postop.notna() if "ct_postop" in c3.columns else c3.report.notna()
    in4 = set(read("step4_clustering_table", ["pid"]).pid)
    in8 = set(read("step8_clustering_inputs", ["pid"]).pid)
    inc = set(x.pid)
    ch = read("step4_clustering_table", ["pid", "charlson"]).set_index("pid").charlson if "charlson" in \
        pq.ParquetFile(OUT / "step4_clustering_table.parquet").schema_arrow.names else pd.Series(dtype=float)
    P["charlson"] = num(ch.reindex(P.index))
    hc = has_ct.reindex(P.index).fillna(False).astype(bool)
    P["group"] = np.select([P.index.isin(inc), ~hc, ~P.index.isin(in4), ~P.index.isin(in8)],
                           ["included", "1 no baseline head CT", "2 no baseline lab", "3 post-operative CT only"],
                           "4 no SDH described on CT")
    print("Patients by primary reason (hierarchy 1 -> 4):")
    print(P.group.value_counts().sort_index().map(hide).to_string())
    VARS = [("age, years", "age", "c"), ("female", "female", "b"), ("Charlson (if in step 4)", "charlson", "c"),
            ("year", "year", "c"), ("transferred in", "transferred_in", "b"), ("in-hospital death", "died", "b"),
            ("death within 24 h", "death_24h", "b"), ("ICU", "icu", "b"), ("SDH surgery", "surgery", "b"),
            ("length of stay, days", "los", "c")]
    inc_ = P[P.group == "included"]; rows = []
    groups = ["included", "all excluded"] + sorted(g for g in P.group.unique() if g[0].isdigit())
    for label, col, kind in VARS:
        if col not in P.columns: continue
        r = {"variable": label}
        for gname in groups:
            d = P[P.group != "included"] if gname == "all excluded" else P[P.group == gname]
            r[gname] = (npct(d[col]) if kind == "b" else med(d[col])) + f"  [n={hide(d[col].notna().sum())}]"
            if gname != "included":
                f_ = smd_bin if kind == "b" else smd_cont
                r[f"SMD {gname[:2]}"] = round(f_(inc_[col], d[col]), 2)
        rows.append(r)
    # hospital: largest difference in a hospital's share (percentage points), not shown by hospital
    sh_i = inc_.hospital.value_counts(normalize=True); sh_e = P[P.group != "included"].hospital.value_counts(normalize=True)
    diff = (sh_i.reindex(sh_i.index.union(sh_e.index), fill_value=0) - sh_e.reindex(sh_i.index.union(sh_e.index), fill_value=0)).abs()
    rows.append({"variable": "hospital: largest share difference, points", "included": f"{100 * diff.max():.1f}"})
    tab = pd.DataFrame(rows)
    print("\nIncluded vs excluded. SMD = standardized mean difference vs included (|SMD| > 0.1 flagged *):")
    show = tab.copy()
    for c in [c for c in show.columns if c.startswith("SMD")]:
        show[c] = show[c].map(lambda v: "" if pd.isna(v) else f"{v:+.2f}{'*' if abs(v) > 0.1 else ''}")
    print(show.to_string(index=False))
    save(tab, "3_included_excluded")


# =========================================================================================================
if "6" in PARTS:
    header("PART 6. Missing data (FIML under missing at random; this part DESCRIBES missingness, it cannot prove MAR)")
    NR = {"thickness_level": "0", "mass_effect_level": "0", "laterality": "not described", "acuity": "not described",
          "fracture_level": "0"}
    miss = pd.DataFrame(index=x.index)
    for c in LABS: miss[c] = pd.isna(num(x[c]))
    for c, v in NR.items(): miss[c + " (not reported)"] = x[c].astype(str) == v
    rows = []
    for c in miss.columns:
        r = {"input": c, "all": f"{100 * miss[c].mean():.1f}%"}
        for p in ORDER:
            r[SHORT[p]] = f"{100 * miss.loc[x.phenotype == p, c].mean():.1f}%"
        rows.append(r)
    tab = pd.DataFrame(rows)
    print("% missing per input, overall and by phenotype (CT features: % 'not reported'):")
    print(tab.to_string(index=False))
    save(tab, "6_missing_by_phenotype")
    nmiss = miss[LABS].sum(axis=1)
    print("\nNumber of the 10 labs missing per patient:")
    print(nmiss.value_counts().sort_index().map(hide).to_string())
    pat = miss[LABS].apply(lambda r: " + ".join(c for c in LABS if r[c]) or "(none missing)", axis=1)
    top = pat.value_counts().head(10)
    print("\nMost common missing-lab patterns:")
    print(top.map(hide).to_string())
    save(pd.DataFrame({"pattern": top.index, "patients": top.map(hide).values}), "6_missing_patterns")
    # tested vs untested: in-hospital death, adjusted for age, sex and phenotype
    d = x[["pid"] + LABS].merge(t[["pid", "age", "female", "died", "phenotype"]], on="pid")
    rows = []
    for c in LABS:
        d["untested"] = pd.isna(num(d[c])).astype(float)
        if d.untested.sum() < 20:
            rows.append({"lab": c, "untested": npct(d.untested), "death OR untested vs tested": "-"}); continue
        m = logit(f"died ~ untested + age + female + C(phenotype)", d[["died", "untested", "age", "female", "phenotype"]].dropna())
        if m is None:
            rows.append({"lab": c, "untested": npct(d.untested), "death OR untested vs tested": "-"}); continue
        lo, hi = np.exp(m.conf_int().loc["untested"])
        rows.append({"lab": c, "untested": npct(d.untested),
                     "death OR untested vs tested": f"{np.exp(m.params['untested']):.2f} ({lo:.2f}-{hi:.2f})",
                     "p": f"{m.pvalues['untested']:.2g}"})
        record("6 missing data", "died", "clustered cohort", len(d), "tested", "age + female + phenotype", "logistic",
               f"{c} untested", np.exp(m.params["untested"]), lo, hi, m.pvalues["untested"])
    tab = pd.DataFrame(rows)
    print("\nDeath in untested vs tested patients (adjusted for age, sex, phenotype). This describes WHO gets tested;")
    print("an OR far from 1 means testing depends on illness, which the 'not tested' refit (b_refits.py) checks:")
    print(tab.to_string(index=False))
    save(tab, "6_tested_vs_untested")


# =========================================================================================================
if "4a" in PARTS:
    header("PART 4a. Baseline timing: labs vs the first reversal, TXA and blood-product treatment")
    link = read("step3_encounter_episodes", ["pid", "genc_id", "episode_number"])
    link = link[(link.episode_number == 1) & link.pid.isin(set(x.pid))]
    ours = set(link.genc_id)
    t0 = t.set_index("pid").baseline_time_zero
    TREAT = {"reversal": r"phytonadione|phytomenadione|vitamin\s*k\b|\bvit\s*k\b|octaplex|beriplex|kcentra|prothrombin\s*complex"
                         r"|\bpcc\b|idarucizumab|praxbind|andexanet|andexxa|ondexxya|protamine",
             "TXA": r"tranexamic|cyklokapron|\btxa\b",
             "blood products": r"platelet|plasma|\bfp\b|cryo|fibrinogen|red\s*(blood)?\s*cell|\bprbc\b|\brbc\b"}
    events, src = [], {}
    fp = find("pharmacy")
    if fp is not None:
        sch = pq.ParquetFile(fp).schema_arrow
        tcols = [f.name for f in sch if re.search(r"date|time", f.name, re.I)]
        # administration time is preferred; otherwise start; otherwise order
        time_col = next((c for pat in [r"admin", r"start", r"order"] for c in tcols if re.search(pat, c, re.I)), None)
        txt_cols = [f.name for f in sch if str(f.type) in ("string", "large_string") and f.name != "genc_id"]
        if time_col:
            src["pharmacy"] = time_col
            for bt in pq.ParquetFile(fp).iter_batches(batch_size=200_000, columns=["genc_id", time_col] + txt_cols):
                bt = bt.to_pandas(); bt["genc_id"] = bt.genc_id.astype(str); bt = bt[bt.genc_id.isin(ours)]
                if bt.empty: continue
                txt = bt[txt_cols].fillna("").astype(str).agg(" | ".join, axis=1).str.lower()
                for k_, rx in TREAT.items():
                    h = bt.loc[txt.str.contains(rx, regex=True), ["genc_id", time_col]].rename(columns={time_col: "time"})
                    h["treat"] = k_; events.append(h)
    ft = find("transfusion")
    if ft is not None:
        sch = pq.ParquetFile(ft).schema_arrow
        tc = next((f.name for f in sch if re.search(r"(issue|transfus|admin|start).*(date|time)", f.name, re.I)), None)
        if tc:
            src["transfusion"] = tc
            h = pd.read_parquet(ft, columns=["genc_id", tc]).rename(columns={tc: "time"})
            h["genc_id"] = h.genc_id.astype(str); h = h[h.genc_id.isin(ours)]; h["treat"] = "blood products"
            events.append(h)
    print("Treatment time source:", src if src else "none found")
    kind = "ADMINISTRATION" if any(re.search("admin|issue|transfus", v, re.I) for v in src.values()) else "first documented ORDER"
    print(f"Times used are the {kind} times (an order does not prove the treatment was given).")
    ev = pd.concat(events) if events else pd.DataFrame(columns=["genc_id", "time", "treat"])
    ev = ev.merge(link[["genc_id", "pid"]], on="genc_id")
    ev["hours"] = (pd.to_datetime(ev.time, errors="coerce") - pd.to_datetime(ev.pid.map(t0), errors="coerce")).dt.total_seconds() / 3600
    ev = ev[ev.hours.isna() | (ev.hours >= -24)]
    c4 = read("step4_clustering_table", ["pid"] + [f"{c}_hours" for c in LABS] + [f"{c}_from_transfer" for c in LABS])
    c4 = c4.set_index("pid").reindex(x.pid)
    lab_h = pd.DataFrame({c: num(c4[f"{c}_hours"]) if f"{c}_hours" in c4 else np.nan for c in LABS}, index=c4.index)
    last_lab = lab_h.max(axis=1)
    rows = []
    for k_ in list(TREAT) + ["any of these"]:
        e_ = ev if k_ == "any of these" else ev[ev.treat == k_]
        has = set(e_.pid); first_t = e_.dropna(subset=["hours"]).groupby("pid").hours.min()
        ft_ = pd.Series(first_t.reindex(x.pid).values, index=x.pid.values)
        cls_ = np.select([~x.pid.isin(has).values, ft_.isna().values, (last_lab.values < ft_.values)],
                         ["no treatment recorded", "treated, time unknown", "all labs before treatment"],
                         "at least one lab after treatment")
        for p in ["all"] + ORDER:
            m = np.ones(len(x), bool) if p == "all" else (x.phenotype == p).values
            vc = pd.Series(cls_[m]).value_counts()
            r = {"treatment": k_, "group": "all" if p == "all" else SHORT[p], "patients": hide(m.sum())}
            LV = ["no treatment recorded", "all labs before treatment", "at least one lab after treatment",
                  "treated, time unknown"]
            ns = [int(vc.get(lvl, 0)) for lvl in LV]
            small_row = any(0 < n_ < 6 for n_ in ns)          # then show % only, so the <6 cell cannot be back-calculated
            for lvl, n_ in zip(LV, ns):
                pc = f"{100 * n_ / max(m.sum(), 1):.0f}%"
                r[lvl] = "<6" if 0 < n_ < 6 else (pc if small_row else f"{hide(n_)} ({pc})")
            rows.append(r)
        if k_ == "any of these": any_first = ft_
    tab = pd.DataFrame(rows)
    print(tab.to_string(index=False))
    save(tab, "4a_lab_timing_vs_treatment")
    ct_h = read("step3_clustering", ["pid", "ct_hours"]).set_index("pid").ct_hours.reindex(x.pid)
    print("\nHours from time zero: labs (median of each patient's latest clustering lab) and the baseline CT")
    print(f"  latest lab {med(last_lab)}  | CT {med(ct_h)} | CT within 24 h: {npct(num(ct_h) <= 24)}")
    # restriction flags for the baseline24 refit: lab kept if <= 24 h, not from a transfer hospital, before treatment
    keep = pd.DataFrame({"pid": x.pid.values})
    tr_ = pd.DataFrame({c: c4[f"{c}_from_transfer"].astype("boolean").fillna(False).values if f"{c}_from_transfer" in c4
                        else False for c in LABS})
    for c in LABS:
        h = lab_h[c].values
        keep[f"keep_{c}"] = (h <= 24) & ~tr_[c].values & ~(any_first.values <= h)
    keep["ct_within_24h"] = num(ct_h) <= 24
    keep.to_parquet(OUT / "step28_baseline_restriction.parquet", index=False)
    print(f"  saved: step28_baseline_restriction.parquet (used by b_refits.py baseline24) | "
          f"patients with CT <= 24 h: {npct(keep.ct_within_24h)}")


# =========================================================================================================
if "9" in PARTS:
    header("PART 9. Hospital variation (hospitals anonymous: H01 = largest)")
    d = t[t.pid.isin(set(x.pid))].copy()
    size = d.hospital.value_counts()
    anon = {h: f"H{i + 1:02d}" for i, h in enumerate(size.index)}
    d["H"] = d.hospital.map(anon).where(d.hospital.map(size) >= 30, "smaller hospitals (pooled)")
    tab = pd.crosstab(d.H, d.phenotype).reindex(columns=ORDER, fill_value=0)
    n = tab.sum(axis=1); p_all = tab.sum() / n.sum()
    rows = []
    for h in tab.index:
        r = {"hospital": h, "patients": hide(n[h])}
        small_row = any(0 < tab.loc[h, p] < 6 for p in ORDER)   # then round the other shares to 5 points
        for p in ORDER:
            k_ = tab.loc[h, p]; lim = 3 * np.sqrt(p_all[p] * (1 - p_all[p]) / n[h])   # 99.8% funnel limits
            out = abs(k_ / n[h] - p_all[p]) > lim
            sh = 100 * k_ / n[h]; sh = 5 * round(sh / 5) if small_row else sh
            r[SHORT[p]] = ("<6" if 0 < k_ < 6 else f"{sh:.0f}%") + (" !" if out and h.startswith("H") else "")
        rows.append(r)
    out_tab = pd.DataFrame(rows)
    print("Share of each phenotype by hospital ('!' = outside the 99.8% funnel limit, hospitals with >= 30 patients):")
    print(out_tab.to_string(index=False))
    save(out_tab, "9_hospital_shares")
    for p in ORDER:
        sh = tab[p] / n
        print(f"  {SHORT[p]:12s}: overall {100 * p_all[p]:.0f}%, hospital range {100 * sh[n >= 30].min():.0f}%-"
              f"{100 * sh[n >= 30].max():.0f}% (hospitals with >= 30 patients)")
    print(f"  chi-square, phenotype x hospital: p = {stats.chi2_contingency(tab[n >= 30])[1]:.2g}")
    # death: hospital as fixed effect vs random intercept (Bayesian mixed logistic, variational) vs GEE
    d = d[["died", "phenotype", "age", "female", "hospital"]].dropna()
    print("\nDeath ORs vs older large: hospital fixed effect | hospital random intercept | GEE (exchangeable)")
    fe = or_table(d, "phenotype", "died", "age + female + C(hospital)", "9 hospital fixed effect")
    re_, ge = {}, {}
    try:
        from statsmodels.genmod.bayes_mixed_glm import BinomialBayesMixedGLM
        dd = d.copy(); dd["phen"] = dd.phenotype
        mm = BinomialBayesMixedGLM.from_formula(f"died ~ C(phen, Treatment('{REF}')) + age + female",
                                                {"hospital": "0 + C(hospital)"}, dd).fit_vb()
        names_ = mm.model.exog_names
        for i, nm in enumerate(names_):
            if nm.startswith("C(phen"):
                lab_ = nm.split("[T.")[-1].rstrip("]"); b_, s_ = mm.fe_mean[i], mm.fe_sd[i]
                re_[lab_] = f"{np.exp(b_):.2f} ({np.exp(b_ - 1.96 * s_):.2f}-{np.exp(b_ + 1.96 * s_):.2f})"
                record("9 hospital random intercept", "died", "clustered cohort", len(dd), REF, "age + female",
                       "Bayesian mixed logistic (VB), random hospital intercept", lab_, np.exp(b_),
                       np.exp(b_ - 1.96 * s_), np.exp(b_ + 1.96 * s_), np.nan)
        print(f"  hospital random-intercept SD (log-odds): {np.exp(mm.vcp_mean[0]):.2f}")
    except Exception as e:
        print(f"  random intercept model failed: {type(e).__name__}: {str(e)[:150]}")
    try:
        import statsmodels.api as sm, statsmodels.formula.api as smf
        g_ = smf.gee(f"died ~ C(phenotype, Treatment('{REF}')) + age + female", "hospital", d,
                     family=sm.families.Binomial(), cov_struct=sm.cov_struct.Exchangeable()).fit()
        ci = g_.conf_int()
        for nm in g_.params.index:
            if nm.startswith("C(phenotype"):
                lab_ = nm.split("[T.")[-1].rstrip("]")
                ge[lab_] = f"{np.exp(g_.params[nm]):.2f} ({np.exp(ci.loc[nm, 0]):.2f}-{np.exp(ci.loc[nm, 1]):.2f})"
    except Exception as e:
        print(f"  GEE failed: {type(e).__name__}: {str(e)[:150]}")
    cmp_ = pd.DataFrame({"phenotype": [p for p in ORDER[1:]], "fixed effect": [fe.get(p, "-") for p in ORDER[1:]],
                         "random intercept": [re_.get(p, "-") for p in ORDER[1:]], "GEE": [ge.get(p, "-") for p in ORDER[1:]]})
    print(cmp_.to_string(index=False))
    save(cmp_, "9_hospital_models")


# =========================================================================================================
if "29" in PARTS:
    header("PART 29. Which inputs separate the phenotypes? (eta-squared for labs, Cramer's V for categories; 0-1)")
    X = std_labs(x)
    rows = []
    for c in LABS:
        v = X[c]; ok = v.notna()
        grp = [v[ok & (x.phenotype == p)] for p in ORDER]
        ss_b = sum(len(gg) * (gg.mean() - v[ok].mean()) ** 2 for gg in grp if len(gg))
        ss_t = ((v[ok] - v[ok].mean()) ** 2).sum()
        rows.append({"input": c, "block": "lab", "separation": ss_b / ss_t if ss_t else np.nan})
    for c in CAT:
        tab = pd.crosstab(x[c], x.phenotype)
        if tab.shape[0] < 2: continue
        chi2 = stats.chi2_contingency(tab)[0]
        v = np.sqrt(chi2 / (tab.values.sum() * (min(tab.shape) - 1)))
        rows.append({"input": c, "block": "Charlson" if c == "charlson_group" else "CT", "separation": v})
    sep = pd.DataFrame(rows).sort_values("separation", ascending=False)
    sep["separation"] = sep.separation.round(3)
    print(sep.to_string(index=False))
    print("\nMean by block:", sep.groupby("block").separation.mean().round(3).to_dict())
    print("(the drop-one, labs-only and CT-only refits are in b_refits.py)")
    save(sep, "29_input_separation")


# =========================================================================================================
if "30" in PARTS:
    header("PART 30. Baseline CT choice (rule: pre-op > mentions SDH > plain over vessel study > earliest)")
    c3 = read("step3_clustering", ["pid", "genc_id"])
    c3 = c3[c3.pid.isin(set(x.pid))]
    ct = pd.read_csv(OUT / "step2_ct.csv", dtype={"genc_id": str})
    d = c3.merge(ct, on="genc_id", how="left")
    if "ct_type" in d: print("Chosen CT type:\n" + d.ct_type.value_counts().map(hide).to_string())
    if "n_ct_reports" in d: print(f"More than one head CT report in the window: {npct(num(d.n_ct_reports) > 1)}")
    fc = OUT / "step2_ct_candidates.parquet"
    if fc.exists():
        cand = read("step2_ct_candidates")
        cand = cand[cand.genc_id.isin(set(c3.genc_id))]
        el = cand[(~cand.ct_postop.astype(bool)) & cand.ct_sdh_mentioned.astype(bool)].copy()
        el["ct_time"] = pd.to_datetime(el.ct_time, errors="coerce")
        earliest = el.sort_values("ct_time").groupby("genc_id").head(1).set_index("genc_id")
        chosen = el.assign(pr=el.ct_type.map({"plain head CT": 1, "vessel study": 2})).sort_values(["pr", "ct_time"]) \
                   .groupby("genc_id").head(1).set_index("genc_id")
        both = earliest[["ct_time", "ct_type"]].join(chosen[["ct_time", "ct_type"]], rsuffix="_chosen", how="inner")
        later = both.ct_time_chosen > both.ct_time
        gap = (both.ct_time_chosen - both.ct_time).dt.total_seconds() / 3600
        print(f"Chosen CT is NOT the earliest eligible CT: {npct(later)} | hours later, median (IQR): {med(gap[later])}")
        print(f"  ... because an earlier vessel study was skipped for a later plain CT: "
              f"{npct(later & (both.ct_type == 'vessel study'))}")
        save(pd.DataFrame({"measure": ["chosen not earliest", "gap hours (if later)", "earlier vessel study skipped"],
                           "value": [npct(later), med(gap[later]), npct(later & (both.ct_type == "vessel study"))]}),
             "30_ct_choice")
        print("  If this is above ~5%, the next step is to run the NLP on the earliest reports and compare levels.")
    else:
        print("step2_ct_candidates.parquet not found: re-run step 2c (it now also saves every candidate CT, no text).")


# =========================================================================================================
if "32" in PARTS:
    header("PART 32. The small SDH group: isolated vs with another intracranial injury")
    mm = thickness_mm()
    d = x.merge(t[["pid", "age", "died", "icu", "home", "surgery", "los"]], on="pid", how="left")
    oc = read("step4_outcomes_clean", ["pid", "transferred_in"])
    d = d.merge(oc, on="pid", how="left")
    d["mm"] = d.pid.map(mm)
    other = (d.sah == "yes") | (d.brain_bleed_or_contusion == "yes") | (d.ivh == "yes") | \
            (d.get("edh", pd.Series("no", index=d.index)).astype(str) == "yes") | (num(d.fracture_level) >= 2)
    d["grp"] = np.where(d.phenotype != "small, low-risk SDH", d.phenotype.map(SHORT),
                        np.where(other, "small + other injury", "small isolated"))
    cols = ["small isolated", "small + other injury"] + [SHORT[p] for p in ORDER if p != "small, low-risk SDH"]
    rows = []
    def add(label, fn):
        rows.append({"": label, **{c: fn(d[d.grp == c]) for c in cols}})
    add("patients", lambda g: hide(len(g)))
    add("age", lambda g: med(g.age, 0))
    add("thickness reported in mm", lambda g: pct(g.mm.notna()))
    add("thickness mm (if reported)", lambda g: med(g.mm))
    for lv, nm in [(0, "not measured"), (1, "< 10 mm"), (2, "10-20 mm"), (3, "> 20 mm")]:
        add(f"thickness level: {nm}", lambda g, lv=lv: pct(num(g.thickness_level) == lv))
    for lv in [0, 1, 2, 3]:
        add(f"mass effect level {lv}", lambda g, lv=lv: pct(num(g.mass_effect_level) == lv))
    add("SAH", lambda g: pct(g.sah == "yes")); add("contusion / brain bleed", lambda g: pct(g.brain_bleed_or_contusion == "yes"))
    add("IVH", lambda g: pct(g.ivh == "yes")); add("skull fracture", lambda g: pct(num(g.fracture_level) >= 2))
    add("transferred in", lambda g: pct(g.transferred_in.astype("boolean")))
    add("OUT in-hospital death", lambda g: pct(g.died)); add("OUT ICU", lambda g: pct(g.icu))
    add("OUT SDH surgery", lambda g: pct(g.surgery)); add("OUT discharged home", lambda g: pct(g.home))
    add("OUT LOS days", lambda g: med(g.los))
    tab = pd.DataFrame(rows)
    print(tab.to_string(index=False))
    save(tab, "32_small_sdh_split")
    big = {p: pct(num(d[d.phenotype == p].thickness_level) >= 2) for p in ORDER}
    print(f"\nNaming check - share with thickness >= 10 mm: " + ", ".join(f"{SHORT[p]} {v}" for p, v in big.items()))
    print("The name 'small SDH, limited mass effect' fits if most of the group is isolated with low thickness and"
          " mass effect;\notherwise use a neutral name (e.g. 'limited SDH with associated injury').")

save_master("a")
print("\nDone.")
