# =====================================================================
# SEX DIFFERENCES IN SDH MANAGEMENT: MEDICATIONS, REVERSAL, PROCESS OF CARE, RECURRENCE, PALLIATIVE CARE
# Standalone script (sex-differences paper, with sex_mass_effect.py). Run on GEMINI after the v3 pipeline
# (needs steps 3, 4, 4f, 8, 14c, 17, 18). Cohort = the clustered cohort (step 14c), first episode.
#   python sex_treatment.py        (or paste into a notebook cell)
#
# Pre-specified analyses (report all; p-values are also corrected for multiple testing, Benjamini-Hochberg):
#   A. anticoagulation and reversal
#      - anticoagulant / antiplatelet at presentation (pharmacy order within 24 h) by sex
#      - warfarin: vitamin K, PCC, any reversal within 24 h;  INR >= 1.5: vitamin K or PCC within 24 h
#      - DOAC (apixaban, rivaroxaban, edoxaban, dabigatran): PCC / andexanet / idarucizumab within 24 h
#      - hours from time zero to first reversal dose, women vs men
#   B. other treatments: tranexamic acid, levetiracetam (seizure prophylaxis), dexamethasone, transfusion
#   C. process of care: ICU, transfer to another acute hospital, SDH surgery, MMA embolization, length of stay
#   D. recurrence: re-operation and readmission within 90 days (survivors)
#   E. palliative care (ICD-10-CA Z51.5) by sex; surgery in the thickest bleeds with / without palliative patients
#   F. age x sex: OR women vs men by age band for key outcomes, with interaction test
# Each outcome: n / N by sex, OR women vs men adjusted for age, then fully adjusted
# (age, phenotype, thickness, mass effect, Charlson, FI-Lab), then + hospital.
# Privacy: aggregate output only; counts under 6 shown as "<6"; no hospital names.
# Outputs (in OUT): sextx_results.csv, sextx_age.csv
# =====================================================================
import re, warnings
import numpy as np, pandas as pd, pyarrow.parquet as pq
import statsmodels.formula.api as smf
from scipy import stats
from pathlib import Path
warnings.filterwarnings("ignore")
DATA = Path("/mnt/nfs/project/subdural_hematoma_endotypes/gemini_sdh_cohort_v1")
OUT = Path("/mnt/nfs/home/sdh_endotypes/sdh_phenotype_outputv2")
pd.set_option("display.width", 250, "display.max_rows", 200, "display.max_colwidth", 60)
def find(name):
    for fp in (DATA / f"{name}.parquet", DATA / "raw" / f"{name}.parquet"):
        if fp.exists(): return fp
def npct(s):
    s = s.dropna().astype(bool); n, N = int(s.sum()), len(s)
    return "-" if not N else (f"{n:,} / {N:,} ({100 * n / N:.0f}%)" if n >= 6 or n == 0 else f"<6 / {N:,}")
def med(s, d=1):
    s = pd.to_numeric(s, errors="coerce").dropna()
    return f"{s.median():.{d}f} ({s.quantile(.25):.{d}f}-{s.quantile(.75):.{d}f})" if len(s) >= 6 else "-"
SHOWN = []
def logit(formula, d):
    for kw in ({}, {"method": "bfgs", "maxiter": 3000}):
        try:
            m = smf.logit(formula, data=d).fit(disp=0, **kw)
            if np.isfinite(m.llf) and np.isfinite(m.bse.get("female", np.nan)): return m
        except Exception as e:
            if not SHOWN:
                SHOWN.append(1); print(f"  [model error, shown once] {type(e).__name__}: {str(e)[:200]}")
    return None
def or_ci(m, term="female"):
    if m is None or term not in m.params: return "-"
    lo, hi = m.conf_int().loc[term]
    return f"{np.exp(m.params[term]):.2f} ({np.exp(lo):.2f}-{np.exp(hi):.2f})"
def pval(m, term="female"):
    return m.pvalues[term] if m is not None and term in m.params else np.nan
def drop_flat(d, y, col):
    if d.empty: return d
    return d.loc[d.groupby(col)[y].transform(lambda s: 0 < s.sum() < len(s)).astype(bool)]
def lr_p(full, red):
    if full is None or red is None: return np.nan
    return stats.chi2.sf(2 * (full.llf - red.llf), full.df_model - red.df_model)

# ---- cohort ----------------------------------------------------------------------------------------------
RENAME = {"elderly, large isolated SDH": "older, large isolated SDH", "coagulopathic, multimorbid": "multimorbid",
          "blood cancer / marrow": "low platelets / marrow"}
names = pd.read_csv(OUT / "step14c_phenotype_names.csv", dtype={"pid": str})[["pid", "phenotype"]].replace(RENAME)
f = pd.read_parquet(OUT / "FINAL_clustering_table_nlp.parquet", columns=["pid", "age", "sex", "inr"]).astype({"pid": str})
x8 = pd.read_parquet(OUT / "step8_clustering_inputs.parquet",
                     columns=["pid", "thickness_level", "mass_effect_level", "charlson_group"]).astype({"pid": str})
oc = pd.read_parquet(OUT / "step4_outcomes_clean.parquet").astype({"pid": str})
hosp = pd.read_parquet(OUT / "step4_clustering_table.parquet", columns=["pid", "hospital_num"]).astype({"pid": str})
surg = pd.read_parquet(OUT / "step4f_ct_surgery_flags.parquet", columns=["pid", "sdh_surgery_code"]).astype({"pid": str})
fr = pd.read_parquet(OUT / "step17_frailty_patients.parquet", columns=["pid", "fi_lab"]).astype({"pid": str})
tr = pd.read_parquet(OUT / "step18_treatments_patients.parquet").astype({"pid": str})
tr = tr.drop(columns=[c for c in ["phenotype", "subgroup", "group"] if c in tr.columns])
t = (names.merge(f, on="pid", how="left").merge(x8, on="pid", how="left").merge(oc, on="pid", how="left")
     .merge(hosp, on="pid", how="left").merge(surg, on="pid", how="left").merge(fr, on="pid", how="left")
     .merge(tr, on="pid", how="left"))
t["sex1"] = t.sex.astype(str).str.upper().str[:1]
t = t[t.sex1.isin(["F", "M"])].copy()

def flag(*cols):                                   # any of the step-18 columns that exist
    cols = [c for c in cols if c in t.columns]
    return t[cols].fillna(False).astype(bool).any(axis=1).astype(float) if cols else pd.Series(np.nan, index=t.index)
H = " [<=24 h]"
t["warfarin"] = flag("ANTICOAG warfarin" + H)
t["doac"] = flag(*[f"ANTICOAG {d}{H}" for d in ["apixaban", "rivaroxaban", "edoxaban", "dabigatran"]])
t["anticoag"] = ((t.warfarin == 1) | (t.doac == 1)).astype(float)
t["antiplatelet"] = flag("ANTIPLATELET aspirin" + H, "ANTIPLATELET clopidogrel / ticagrelor / prasugrel" + H)
t["vitk24"] = flag("REVERSAL vitamin K" + H)
t["pcc24"] = flag("REVERSAL PCC (Octaplex / Beriplex)" + H)
t["doac_rev24"] = flag("REVERSAL PCC (Octaplex / Beriplex)" + H, "REVERSAL andexanet (Xa inhibitors)" + H,
                       "REVERSAL idarucizumab (dabigatran)" + H)
t["any_rev24"] = ((t.vitk24 == 1) | (t.doac_rev24 == 1)).astype(float)
t["txa24"] = flag("HEMOSTATIC tranexamic acid" + H)
t["lev24"] = flag("OTHER levetiracetam" + H)
t["dex"] = flag("OTHER dexamethasone")
t["transfusion"] = flag("BLOOD transfusion (CCI 1LZ19)")
t["platelets_plasma"] = flag("BLOOD platelets / plasma / cryo (if in pharmacy)")

t["female"] = (t.sex1 == "F").astype(float)
t["age"] = pd.to_numeric(t.age, errors="coerce")
t["inr"] = pd.to_numeric(t.inr, errors="coerce")
t["died"] = t.inpatient_death.astype("boolean").fillna(False).astype(float)
b = lambda c: t[c].astype("boolean").astype(float) if c in t.columns else pd.Series(np.nan, index=t.index)
t["icu"], t["transfer_acute"], t["mma"] = b("icu_admission"), b("discharged_to_acute_hospital"), b("mma_embolization")
t["reop90"], t["readmit90"] = b("reop_90d"), b("readmit_90d")
t["surgery"] = t.sdh_surgery_code.astype("boolean").fillna(False).astype(float)
t["los"] = pd.to_numeric(t.los_days, errors="coerce")
t["fi_lab"] = pd.to_numeric(t.fi_lab, errors="coerce"); t["fi_lab"] = t.fi_lab.fillna(t.fi_lab.median())
t["age_band"] = pd.cut(t.age, [0, 64.99, 79.99, 200], labels=["<65", "65-79", "80+"]).astype(str)
t["hospital"] = t.hospital_num.astype(str)
t["T"] = t.thickness_level.astype("Int64").astype(str)
t["M"] = t.mass_effect_level.astype("Int64").astype(str)
for c in ["phenotype", "charlson_group", "hospital", "T", "M", "age_band"]:
    t[c] = np.asarray(t[c].astype(str), dtype=object)

# ---- palliative care (Z51.5) and hours to first reversal (re-read source tables) -----------------------------
link = pd.read_parquet(OUT / "step3_encounter_episodes.parquet", columns=["pid", "genc_id", "episode_number"])
link = link[link.episode_number == 1].astype({"genc_id": str, "pid": str})
link = link[link.pid.isin(set(t.pid))]; ours = set(link.genc_id)
pal = set()
for name in ["ipdiagnosis", "erdiagnosis"]:
    fp = find(name)
    if fp is None: continue
    cols = pq.ParquetFile(fp).schema_arrow.names
    cc = next((c for c in ["diagnosis_code", "er_diagnosis_code"] if c in cols), None)
    if cc is None: continue
    for bt in pq.ParquetFile(fp).iter_batches(batch_size=200_000, columns=["genc_id", cc]):
        bt = bt.to_pandas(); bt["genc_id"] = bt.genc_id.astype(str)
        bt = bt[bt.genc_id.isin(ours)]
        code = bt[cc].astype(str).str.upper().str.replace(r"[^A-Z0-9]", "", regex=True)
        pal |= set(bt.loc[code.str.startswith("Z515"), "genc_id"])
t["palliative"] = t.pid.isin(set(link.loc[link.genc_id.isin(pal), "pid"])).astype(float)

REV = re.compile(r"phytonadione|phytomenadione|vitamin\s*k\b|\bvit\s*k\b|octaplex|beriplex|kcentra|prothrombin\s*complex"
                 r"|\bpcc\b|idarucizumab|praxbind|andexanet|andexxa|ondexxya", re.I)
t["rev_hours"] = np.nan
fp = find("pharmacy")
if fp is not None:
    schema = pq.ParquetFile(fp).schema_arrow
    text_cols = [x.name for x in schema if str(x.type) in ("string", "large_string") and x.name != "genc_id"]
    time_col = next((c for c in schema.names if re.search(r"(order|start|admin).*(date|time)", c, re.I)), None)
    if time_col:
        hits = []
        for bt in pq.ParquetFile(fp).iter_batches(batch_size=200_000, columns=["genc_id"] + text_cols + [time_col]):
            bt = bt.to_pandas(); bt["genc_id"] = bt.genc_id.astype(str)
            bt = bt[bt.genc_id.isin(ours)]
            if bt.empty: continue
            txt = bt[[c for c in text_cols if c != time_col]].fillna("").astype(str).agg(" | ".join, axis=1)
            hits.append(bt.loc[txt.str.contains(REV), ["genc_id", time_col]])
        if hits:
            h = pd.concat(hits).merge(link[["genc_id", "pid"]], on="genc_id")
            h = h.merge(t[["pid", "baseline_time_zero"]], on="pid")
            h["hrs"] = (pd.to_datetime(h[time_col], errors="coerce")
                        - pd.to_datetime(h.baseline_time_zero, errors="coerce")).dt.total_seconds() / 3600
            first = h[h.hrs.between(-6, 24 * 7)].groupby("pid").hrs.min()
            t["rev_hours"] = t.pid.map(first)

NUMS = ["age", "inr", "female", "died", "icu", "transfer_acute", "mma", "reop90", "readmit90", "surgery", "los", "fi_lab",
        "warfarin", "doac", "anticoag", "antiplatelet", "vitk24", "pcc24", "doac_rev24", "any_rev24", "txa24", "lev24",
        "dex", "transfusion", "platelets_plasma", "palliative", "rev_hours", "thickness_level", "mass_effect_level"]
for c in NUMS:                                        # plain numpy floats (older statsmodels / patsy)
    t[c] = pd.to_numeric(pd.Series(np.asarray(t[c], dtype=object), index=t.index), errors="coerce").astype("float64")
t = t[t.age.notna()].reset_index(drop=True)
print(f"cohort: {len(t):,} (women {int(t.female.sum()):,}, men {int((1 - t.female).sum()):,})")
print(f"palliative care code (Z51.5) found for {npct(t.palliative == 1)} patients")

# ---- engine --------------------------------------------------------------------------------------------------
FULL = "age + C(phenotype) + C(T) + C(M) + C(charlson_group) + fi_lab"
ROWS = []
def analyse(section, label, y, d, full=FULL, hospital=True):
    d = d[d[y].notna()]
    if d.empty or d[y].nunique() < 2:
        print(f"  {label:58s} not enough data"); return
    ev = d.groupby("female")[y].agg(["sum", "size"])
    fit = len(ev) == 2 and (ev["sum"] >= 1).all() and (ev["sum"] < ev["size"]).all() and d[y].sum() >= 10
    if not fit:                                         # no events (or all events) in one sex: show counts only
        ROWS.append({"section": section, "outcome": label, "women": npct(d[y][d.female == 1]), "men": npct(d[y][d.female == 0]),
                     "OR age-adj.": "-", "OR fully adj.": "-", "p (fully adj.)": np.nan, "OR + hospital": "-"})
        print(f"  {label:58s} W {npct(d[y][d.female == 1]):>22s}  M {npct(d[y][d.female == 0]):>22s}  (too few events for a model)")
        return
    ma = logit(f"{y} ~ female + age", d)
    mf = logit(f"{y} ~ female + {full}", d)
    mh = None
    if hospital:
        dh = drop_flat(d, y, "hospital")
        mh = logit(f"{y} ~ female + {full} + C(hospital)", dh) if len(dh) > 200 else None
    row = {"section": section, "outcome": label, "women": npct(d[y][d.female == 1]), "men": npct(d[y][d.female == 0]),
           "OR age-adj.": or_ci(ma), "OR fully adj.": or_ci(mf), "p (fully adj.)": pval(mf),
           "OR + hospital": or_ci(mh)}
    ROWS.append(row)
    print(f"  {label:58s} W {row['women']:>22s}  M {row['men']:>22s}  age-adj {row['OR age-adj.']:>17s}"
          f"  full {row['OR fully adj.']:>17s}  +hosp {row['OR + hospital']:>17s}")

print("\n=== A. Anticoagulation and reversal ===")
analyse("A", "anticoagulant (warfarin or DOAC) at presentation", "anticoag", t)
analyse("A", "warfarin at presentation", "warfarin", t)
analyse("A", "DOAC at presentation", "doac", t)
analyse("A", "antiplatelet at presentation", "antiplatelet", t)
w = t[t.warfarin == 1]; dd = t[t.doac == 1]; hi = t[t.inr >= 1.5]
print(f"  -- on warfarin: {len(w):,};  on a DOAC: {len(dd):,};  INR >= 1.5: {len(hi):,}")
analyse("A", "warfarin: vitamin K within 24 h", "vitk24", w, hospital=False)
analyse("A", "warfarin: PCC within 24 h", "pcc24", w, hospital=False)
analyse("A", "warfarin: any reversal within 24 h", "any_rev24", w, hospital=False)
analyse("A", "INR >= 1.5: vitamin K or PCC within 24 h", "any_rev24", hi, hospital=False)
analyse("A", "DOAC: PCC / andexanet / idarucizumab within 24 h", "doac_rev24", dd, hospital=False)
rv = t[(t.anticoag == 1) & t.rev_hours.notna()]
if len(rv) >= 12:
    hw, hm = rv.rev_hours[rv.female == 1], rv.rev_hours[rv.female == 0]
    p_mw = stats.mannwhitneyu(hw, hm).pvalue if len(hw) >= 6 and len(hm) >= 6 else np.nan
    print(f"  hours to first reversal dose (anticoagulated, reversed): women {med(hw)}  men {med(hm)}  Mann-Whitney p {p_mw:.2g}")
    ROWS.append({"section": "A", "outcome": "hours to first reversal, median (IQR)", "women": med(hw), "men": med(hm),
                 "OR age-adj.": "", "OR fully adj.": "", "p (fully adj.)": p_mw, "OR + hospital": ""})
    try:
        lm = smf.ols(f"np.log(rev_hours + 1) ~ female + {FULL}", data=rv).fit()
        r_ = np.exp(lm.params["female"]); lo, hi_ = np.exp(lm.conf_int().loc["female"])
        print(f"  time to reversal, women / men ratio (adjusted, log scale): {r_:.2f} ({lo:.2f}-{hi_:.2f})")
    except Exception as e:
        print(f"  time-to-reversal model did not fit ({type(e).__name__})")
else:
    print("  hours to first reversal: pharmacy times not available or too few reversed patients")

print("\n=== A2. Check: time to first reversal dose (vitamin K / PCC / andexanet / idarucizumab) by sex ===")
print("  (pharmacy anticoagulant orders miss patients whose home anticoagulant was stopped on arrival; INR is a check)")
for lab, d in [("anticoagulant order within 24 h", t[t.anticoag == 1]), ("INR >= 1.5", t[t.inr >= 1.5]),
               ("INR >= 2.0", t[t.inr >= 2.0])]:
    for sx, v in (("women", 1), ("men", 0)):
        g = d[d.female == v]; r = g.rev_hours.dropna()
        print(f"  {lab:32s} {sx:5s}: reversed {npct(g.rev_hours.notna()):>20s}   hours median (IQR) {med(r):>18s}"
              f"   within 6 h of those reversed {npct(r <= 6) if len(r) >= 6 else '-':>18s}")
    r = d[d.rev_hours.notna()]
    if (r.female == 1).sum() >= 6 and (r.female == 0).sum() >= 6:
        print(f"  {'':32s} Mann-Whitney p {stats.mannwhitneyu(r.rev_hours[r.female == 1], r.rev_hours[r.female == 0]).pvalue:.2g}")

print("\n=== B. Other treatments ===")
analyse("B", "tranexamic acid within 24 h", "txa24", t)
analyse("B", "levetiracetam within 24 h (seizure prophylaxis)", "lev24", t)
analyse("B", "dexamethasone (any time)", "dex", t)
analyse("B", "red cell transfusion (CCI 1LZ19)", "transfusion", t)
analyse("B", "platelets / plasma (pharmacy)", "platelets_plasma", t)

print("\n=== C. Process of care ===")
analyse("C", "ICU admission", "icu", t)
analyse("C", "transfer to another acute hospital", "transfer_acute", t)
analyse("C", "SDH surgery", "surgery", t)
analyse("C", "MMA embolization", "mma", t)
s = t[(t.died == 0) & t.los.notna() & (t.los > 0)]
try:
    lm = smf.ols(f"np.log(los) ~ female + {FULL}", data=s).fit()
    r_ = np.exp(lm.params["female"]); lo, hi_ = np.exp(lm.conf_int().loc["female"])
    print(f"  length of stay, survivors: women {med(s.los[s.female == 1])}  men {med(s.los[s.female == 0])} days;"
          f"  adjusted ratio women / men {r_:.2f} ({lo:.2f}-{hi_:.2f})")
    ROWS.append({"section": "C", "outcome": "length of stay, survivors (days)", "women": med(s.los[s.female == 1]),
                 "men": med(s.los[s.female == 0]), "OR age-adj.": "", "OR fully adj.": f"ratio {r_:.2f} ({lo:.2f}-{hi_:.2f})",
                 "p (fully adj.)": lm.pvalues["female"], "OR + hospital": ""})
except Exception as e:
    print(f"  length-of-stay model did not fit ({type(e).__name__})")

print("\n=== D. Recurrence (survivors) ===")
sv = t[t.died == 0]
analyse("D", "re-operation within 90 days", "reop90", sv)
analyse("D", "re-operation within 90 days, among operated", "reop90", sv[sv.surgery == 1], hospital=False)
analyse("D", "readmission within 90 days", "readmit90", sv)

print("\n=== E. Palliative care ===")
analyse("E", "palliative care code (Z51.5)", "palliative", t)
analyse("E", "palliative care code, among deaths", "palliative", t[t.died == 1], hospital=False)
thick = t[t.thickness_level == t.thickness_level.max()]
analyse("E", "surgery, thickest bleeds (all)", "surgery", thick, hospital=False)
analyse("E", "surgery, thickest bleeds, no palliative code", "surgery", thick[thick.palliative == 0], hospital=False)

# ---- F. age x sex --------------------------------------------------------------------------------------------
print("\n=== F. OR women vs men by age band (fully adjusted) and age x sex interaction ===")
AGE = []
for label, y, d in [("SDH surgery", "surgery", t), ("ICU admission", "icu", t), ("in-hospital death", "died", t),
                    ("palliative care code", "palliative", t), ("warfarin: any reversal within 24 h", "any_rev24", w),
                    ("anticoagulant at presentation", "anticoag", t)]:
    d = d[d[y].notna()]; row = {"outcome": label}
    for band in ["<65", "65-79", "80+"]:
        g = d[d.age_band == band]
        row[band] = or_ci(logit(f"{y} ~ female + {FULL}", g)) if g[y].sum() >= 10 else "too few"
    if d[y].sum() >= 30:
        fi = logit(f"{y} ~ female * C(age_band) + {FULL}", d); re_ = logit(f"{y} ~ female + C(age_band) + {FULL}", d)
        row["interaction p"] = f"{lr_p(fi, re_):.2g}"
    else:
        row["interaction p"] = "too few"
    AGE.append(row)
AGE = pd.DataFrame(AGE).set_index("outcome"); print(AGE.to_string()); AGE.to_csv(OUT / "sextx_age.csv")

# ---- multiple testing ----------------------------------------------------------------------------------------
res = pd.DataFrame(ROWS)
p = res["p (fully adj.)"].astype(float); ok = p.notna()
q = pd.Series(np.nan, index=res.index)
if ok.any():
    ps = p[ok].sort_values(); m = len(ps)
    qs = (ps * m / np.arange(1, m + 1)).iloc[::-1].cummin().iloc[::-1].clip(upper=1)
    q[qs.index] = qs
res["q (BH)"] = q.map(lambda v: f"{v:.2g}" if v == v else "")
res["p (fully adj.)"] = p.map(lambda v: f"{v:.2g}" if v == v else "")
print("\n=== Summary (fully adjusted; q = Benjamini-Hochberg across all tests in this script) ===")
print(res[["section", "outcome", "women", "men", "OR fully adj.", "p (fully adj.)", "q (BH)"]].to_string(index=False))
res.to_csv(OUT / "sextx_results.csv", index=False)
print("\nSaved: sextx_results.csv, sextx_age.csv")
print("""How to read: OR < 1 = less often in women than in men with the same age, phenotype, bleed and frailty.
Call a difference real only if q < 0.05; p < 0.05 with q >= 0.05 is exploratory.
Reversal is the key disparity check: women on warfarin / DOAC should be reversed as often and as fast as men.""")
