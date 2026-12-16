# =====================================================================
# SEX AND MASS EFFECT IN SDH: DOES THE SAME HEMATOMA THICKNESS CAUSE MORE MIDLINE SHIFT IN WOMEN?
# Standalone script (separate paper). Run on GEMINI after the v3 pipeline (needs steps 4, 4f, 8, 17, 18; 14c optional).
#   python sex_mass_effect.py        (or paste into a notebook cell)
#
# Question: women have smaller intracranial volume (and men more age-related atrophy). If so, at the same SDH
# thickness (mm), women should have more midline shift, and outcomes should track shift rather than thickness.
#
# Cohort: unilateral SDH with a thickness in mm in the report (NLP; larger side; > 50 mm treated as an error).
# Exposure: sex.  Main outcome: midline shift >= 5 mm (from mm, or "moderate"/"severe" shift wording).
# Midline shift not mentioned is counted as no shift (radiologists almost always report shift when present);
# a sensitivity analysis uses only reports that give shift in mm.
#
#   0. cohort and reporting by sex (is thickness reported equally often in women and men?)
#   1. Table 1 by sex
#   2. midline shift by thickness (5-mm bins), women vs men; model: OR women vs men at the same thickness
#      (spline of thickness, adjusted for age; + acuity; + hospital); sex x thickness interaction
#      predicted % with shift >= 5 mm by thickness, women vs men; thickness where 50% have shift >= 5 mm
#   3. shift in mm, among reports giving shift in mm: mm more shift in women at the same thickness
#   4. skull vs atrophy: the sex difference by age band (<65, 65-79, 80+) and in acute vs chronic SDH
#   5. outcomes (death, SDH surgery, discharged home): OR women vs men adjusted for thickness, then + shift
#      surgery by thickness bin by sex; sex x thickness interaction for surgery (same mm thresholds?)
#   6. sensitivity: include bilateral SDH; shift-in-mm only; adjusted for hospital and year
#
# NOTE: uses the NLP output. Until NLP validation is done, results are preliminary.
# Privacy: aggregate output only; counts under 6 shown as "<6". No hospital names are printed.
# Outputs (in OUT): sexme_table1.csv, sexme_results.csv, sexme_bins.csv, sexme_figure.png
# =====================================================================
import warnings
import numpy as np, pandas as pd
import statsmodels.formula.api as smf
from scipy import stats
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
warnings.filterwarnings("ignore")
OUT = Path("/mnt/nfs/home/sdh_endotypes/sdh_phenotype_outputv2")
pd.set_option("display.width", 250, "display.max_rows", 200, "display.max_colwidth", 60)

def npct(s):
    s = s.dropna().astype(bool); n, N = int(s.sum()), len(s)
    return "-" if not N else (f"{n:,} / {N:,} ({100 * n / N:.0f}%)" if n >= 6 or n == 0 else f"<6 / {N:,}")
def med(s, d=0):
    s = pd.to_numeric(s, errors="coerce").dropna()
    return f"{s.median():.{d}f} ({s.quantile(.25):.{d}f}-{s.quantile(.75):.{d}f})" if len(s) >= 6 else "-"
SHOWN = []
def logit(formula, d):
    for kw in ({}, {"method": "bfgs", "maxiter": 3000}):
        try:
            m = smf.logit(formula, data=d).fit(disp=0, **kw)
            if np.isfinite(m.llf): return m
        except Exception as e:
            if not SHOWN:                                    # show the first error once, to help debugging
                SHOWN.append(1); print(f"  [model error, shown once] {type(e).__name__}: {str(e)[:200]}")
    return None
def or_ci(m, term="female"):
    if m is None or term not in m.params: return "did not fit"
    lo, hi = m.conf_int().loc[term]
    return f"{np.exp(m.params[term]):.2f} ({np.exp(lo):.2f}-{np.exp(hi):.2f}), p {m.pvalues[term]:.2g}"
def lr_p(full, red):
    if full is None or red is None: return "did not fit"
    lr = 2 * (full.llf - red.llf); df = full.df_model - red.df_model
    return f"chi2 {lr:.1f}, df {df:.0f}, p {stats.chi2.sf(lr, df):.2g}"
def drop_flat(d, y, col):
    if d.empty: return d
    return d.loc[d.groupby(col)[y].transform(lambda s: 0 < s.sum() < len(s)).astype(bool)]
RESULTS = []
def keep(section, analysis, result, n=None):
    RESULTS.append({"section": section, "analysis": analysis, "patients": "" if n is None else f"{n:,}", "result": result})
    print(f"  {analysis:70s} {result}")

# ---- load ------------------------------------------------------------------------------------------------
f = pd.read_parquet(OUT / "FINAL_clustering_table_nlp.parquet").astype({"pid": str})
num = lambda c: pd.to_numeric(f[c], errors="coerce") if c in f else pd.Series(np.nan, index=f.index)
low = lambda c: f[c].astype(str).str.strip().str.lower() if c in f else pd.Series("nr", index=f.index)
side = lambda s: num(f"ct_{s}_thickness_mm").fillna(num(f"ct_{s}_thickness_cm") * 10)
thick = pd.concat([side("L"), side("R")], axis=1).max(axis=1)
shift_mm = num("ct_midline_shift_mm").fillna(num("ct_midline_shift_cm") * 10)
shift_word = low("ct_midline_shift_present")
t = pd.DataFrame({"pid": f.pid, "age": num("age"), "sex": f.sex.astype(str).str.upper().str[:1],
                  "thick": thick.where((thick > 0) & (thick <= 50)),
                  "shift_mm": shift_mm.where((shift_mm >= 0) & (shift_mm <= 50)),
                  "shift_word": shift_word})
t["shift_mentioned"] = t.shift_mm.notna() | ~t.shift_word.isin(["nr", "", "nan", "none"])
t["shift5"] = np.where(t.shift_mm.notna(), (t.shift_mm >= 5).astype(float),
                       t.shift_word.isin(["moderate", "severe"]).astype(float))
t["shift_any"] = np.where(t.shift_mm.notna(), (t.shift_mm > 0).astype(float), t.shift_mentioned.astype(float))

x8 = pd.read_parquet(OUT / "step8_clustering_inputs.parquet",
                     columns=["pid", "mass_effect_level", "acuity", "laterality", "charlson_group"]).astype({"pid": str})
oc = pd.read_parquet(OUT / "step4_outcomes_clean.parquet",
                     columns=["pid", "baseline_time_zero", "inpatient_death", "discharged_home"]).astype({"pid": str})
hosp = pd.read_parquet(OUT / "step4_clustering_table.parquet", columns=["pid", "hospital_num"]).astype({"pid": str})
surg = pd.read_parquet(OUT / "step4f_ct_surgery_flags.parquet", columns=["pid", "sdh_surgery_code"]).astype({"pid": str})
t = t.merge(x8, on="pid", how="left").merge(oc, on="pid", how="left").merge(hosp, on="pid", how="left").merge(surg, on="pid", how="left")
fp = OUT / "step17_frailty_patients.parquet"
t = t.merge(pd.read_parquet(fp, columns=["pid", "fi_lab"]).astype({"pid": str}), on="pid", how="left") if fp.exists() else t.assign(fi_lab=np.nan)
fp = OUT / "step18_treatments_patients.parquet"
if fp.exists():
    tr = pd.read_parquet(fp).astype({"pid": str})
    ac = [c for c in tr.columns if c.startswith("ANTICOAG") and c.endswith("[<=24 h]")]
    ap = [c for c in tr.columns if c.startswith("ANTIPLATELET") and c.endswith("[<=24 h]")]
    t = t.merge(pd.DataFrame({"pid": tr.pid, "anticoag": tr[ac].any(axis=1).astype(float),
                              "antiplatelet": tr[ap].any(axis=1).astype(float)}), on="pid", how="left")
else:
    t["anticoag"] = t["antiplatelet"] = np.nan
fp = OUT / "step14c_phenotype_names.csv"
if fp.exists():
    t = t.merge(pd.read_csv(fp, dtype={"pid": str})[["pid", "phenotype"]], on="pid", how="left")

t = t[t.sex.isin(["F", "M"]) & t.age.notna()].copy()
t["female"] = (t.sex == "F").astype(float)
t["Sex"] = np.where(t.female == 1, "women", "men")
t["died"] = t.inpatient_death.astype("boolean").fillna(False).astype(float)
t["home"] = t.discharged_home.astype("boolean").astype(float)
t["surgery"] = t.sdh_surgery_code.astype("boolean").fillna(False).astype(float)
t["fi_lab"] = t.fi_lab.astype(float).fillna(t.fi_lab.median() if t.fi_lab.notna().any() else 0.0)
for c in ["anticoag", "antiplatelet"]: t[c] = t[c].astype(float).fillna(0.0)
t["acute"] = np.where(t.acuity.astype(str).eq("acute"), "acute",
                      np.where(t.acuity.astype(str).isin(["not described", "nan"]), "not described", "chronic / mixed"))
t["age_band"] = pd.cut(t.age, [0, 64.99, 79.99, 200], labels=["<65", "65-79", "80+"]).astype(str)
t["hospital"] = t.hospital_num.astype(str)
t["year"] = pd.to_datetime(t.baseline_time_zero, errors="coerce").dt.year.astype("Int64").astype(str)
t["tbin"] = pd.cut(t.thick, [0, 5, 10, 15, 20, 25, 30, 50], labels=["1-5", "6-10", "11-15", "16-20", "21-25", "26-30", ">30"])
for c in ["acute", "age_band", "hospital", "year", "charlson_group", "laterality", "Sex"]:
    t[c] = np.asarray(t[c].astype(str), dtype=object)
for c in ["age", "thick", "shift_mm", "shift5", "shift_any", "female", "died", "home", "surgery", "fi_lab",
          "anticoag", "antiplatelet", "mass_effect_level"]:      # plain numpy floats (older statsmodels / patsy)
    t[c] = pd.to_numeric(pd.Series(np.asarray(t[c], dtype=object), index=t.index), errors="coerce").astype("float64")
t = t.reset_index(drop=True)

# ---- 0. cohort and reporting -------------------------------------------------------------------------------
print("=== 0. Cohort and reporting by sex ===")
print(f"patients with sex and age: {len(t):,}")
for lab, s in [("thickness given in mm", t.thick.notna()), ("midline shift mentioned", t.shift_mentioned),
               ("midline shift given in mm", t.shift_mm.notna())]:
    print(f"  {lab:30s} women {npct(s[t.female == 1]):>22s}   men {npct(s[t.female == 0]):>22s}")
uni = t[t.thick.notna() & (t.laterality == "unilateral")].copy()
anyl = t[t.thick.notna()].copy()
print(f"MAIN COHORT (unilateral SDH, thickness in mm): {len(uni):,}  (women {int(uni.female.sum()):,}, men {int((1 - uni.female).sum()):,})")
print(f"sensitivity cohort (any laterality, thickness in mm): {len(anyl):,}")

# ---- 1. Table 1 ---------------------------------------------------------------------------------------------
print("\n=== 1. Table 1, main cohort ===")
tab1 = {}
for sx in ("women", "men"):
    g = uni[uni.Sex == sx]
    tab1[sx] = {"patients": f"{len(g):,}", "age": med(g.age), "age 80+": npct(g.age >= 80),
                "thickness, mm": med(g.thick), "midline shift >= 5 mm": npct(g.shift5 == 1),
                "any midline shift": npct(g.shift_any == 1), "shift, mm (if given)": med(g.shift_mm),
                "acute": npct(g.acute == "acute"), "chronic / mixed": npct(g.acute == "chronic / mixed"),
                "Charlson 3+": npct(g.charlson_group == "3+"), "FI-Lab": med(g.fi_lab, 2),
                "anticoagulant first 24 h": npct(g.anticoag == 1), "antiplatelet first 24 h": npct(g.antiplatelet == 1),
                "SDH surgery": npct(g.surgery == 1), "in-hospital death": npct(g.died == 1),
                "discharged home": npct(g.home == 1)}
tab1 = pd.DataFrame(tab1); print(tab1.to_string()); tab1.to_csv(OUT / "sexme_table1.csv")

# ---- 2. shift by thickness ---------------------------------------------------------------------------------
print("\n=== 2. Midline shift >= 5 mm by thickness, women vs men (main cohort) ===")
bins = {}
for b, g in uni.groupby("tbin", observed=True):
    bins[b] = {"women: shift >= 5 mm": npct(g.shift5[g.female == 1]), "men: shift >= 5 mm": npct(g.shift5[g.female == 0]),
               "women: surgery": npct(g.surgery[g.female == 1]), "men: surgery": npct(g.surgery[g.female == 0]),
               "women: death": npct(g.died[g.female == 1]), "men: death": npct(g.died[g.female == 0])}
bins = pd.DataFrame(bins).T.rename_axis("thickness, mm"); print(bins.iloc[:, :2].to_string())
bins.to_csv(OUT / "sexme_bins.csv")

SPL = "bs(thick, df=4)"
print("\nOR shift >= 5 mm, women vs men, at the same thickness:")
m1 = logit(f"shift5 ~ female + age + {SPL}", uni); keep("2. shift >= 5 mm", "age + thickness", or_ci(m1), len(uni))
m2 = logit(f"shift5 ~ female + age + {SPL} + C(acute)", uni); keep("2. shift >= 5 mm", "+ acuity", or_ci(m2), len(uni))
d = drop_flat(drop_flat(uni, "shift5", "hospital"), "shift5", "year")
m3 = logit(f"shift5 ~ female + age + {SPL} + C(acute) + C(hospital) + C(year)", d)
keep("2. shift >= 5 mm", "+ hospital + year", or_ci(m3), len(d))
mi = logit(f"shift5 ~ female * thick + age + {SPL} + C(acute)", uni)
keep("2. shift >= 5 mm", "sex x thickness interaction", lr_p(mi, m2))
ma = logit(f"shift_any ~ female + age + {SPL} + C(acute)", uni); keep("2. any shift", "any midline shift: age + thickness + acuity", or_ci(ma), len(uni))
mme = logit(f"me_high ~ female + age + {SPL} + C(acute)", uni.assign(me_high=(uni.mass_effect_level >= 2).astype(float)))
keep("2. high mass-effect level", "high mass-effect level: age + thickness + acuity", or_ci(mme), len(uni))

GRID = np.arange(3, 36, 1.0)
def curve(m, d, sexval):                        # average predicted % over the cohort, thickness and sex set
    out = []
    for th in GRID:
        dd = d.assign(thick=th, female=float(sexval))
        out.append(100 * m.predict(dd).mean())
    return np.array(out)
cw = cm_ = None
if m2 is not None:
    lo, hi = uni.thick.quantile([.01, .99])
    grid_ok = (GRID >= lo) & (GRID <= hi)
    cw, cm_ = curve(m2, uni, 1), curve(m2, uni, 0)
    print("\nPredicted % with shift >= 5 mm (same age / acuity mix):")
    for th in [5, 10, 15, 20, 25, 30]:
        i = int(np.where(GRID == th)[0][0])
        print(f"  {th:>2d} mm   women {cw[i]:4.0f}%   men {cm_[i]:4.0f}%")
    def at50(c):
        j = np.where(c >= 50)[0]
        return GRID[j[0]] if len(j) else np.nan
    keep("2. shift >= 5 mm", "thickness where 50% have shift >= 5 mm: women", f"{at50(cw):.0f} mm")
    keep("2. shift >= 5 mm", "thickness where 50% have shift >= 5 mm: men", f"{at50(cm_):.0f} mm")

# ---- 3. shift in mm ----------------------------------------------------------------------------------------
print("\n=== 3. Shift in mm (reports giving shift in mm) ===")
mmc = uni[uni.shift_mm.notna()]
lm = None
try:
    lm = smf.ols(f"shift_mm ~ female + age + {SPL} + C(acute)", data=mmc).fit()
    lo, hi = lm.conf_int().loc["female"]
    keep("3. shift mm", "extra mm of shift in women, same thickness", f"{lm.params['female']:+.1f} mm ({lo:+.1f} to {hi:+.1f}), p {lm.pvalues['female']:.2g}", len(mmc))
except Exception as e:
    keep("3. shift mm", "linear model", f"did not fit ({type(e).__name__})", len(mmc))
r = (mmc.shift_mm / mmc.thick)
keep("3. shift mm", "shift / thickness ratio, median (IQR): women", med(r[mmc.female == 1], 2))
keep("3. shift mm", "shift / thickness ratio, median (IQR): men", med(r[mmc.female == 0], 2))
ms = logit(f"shift5 ~ female + age + {SPL} + C(acute)", mmc)
keep("3. shift mm", "OR shift >= 5 mm, only reports giving shift in mm", or_ci(ms), len(mmc))

# ---- 4. skull vs atrophy -------------------------------------------------------------------------------------
print("\n=== 4. Sex difference by age band and by acuity (OR shift >= 5 mm, women vs men) ===")
for b in ["<65", "65-79", "80+"]:
    g = uni[uni.age_band == b]
    keep("4. by age", f"age {b}", or_ci(logit(f"shift5 ~ female + age + {SPL} + C(acute)", g)), len(g))
full = logit(f"shift5 ~ female * C(age_band) + age + {SPL} + C(acute)", uni)
red = logit(f"shift5 ~ female + C(age_band) + age + {SPL} + C(acute)", uni)
keep("4. by age", "sex x age band interaction", lr_p(full, red))
for a in ["acute", "chronic / mixed"]:
    g = uni[uni.acute == a]
    keep("4. by acuity", a, or_ci(logit(f"shift5 ~ female + age + {SPL}", g)), len(g))
print("  (if the sex gap is as large under 65, where atrophy is small, skull size is the likelier reason)")

# ---- 5. outcomes ---------------------------------------------------------------------------------------------
print("\n=== 5. Outcomes: OR women vs men, adjusted for thickness, then + midline shift ===")
ADJ = "age + C(acute) + C(charlson_group) + fi_lab" + "".join(f" + {c}" for c in ["anticoag", "antiplatelet"] if uni[c].nunique() > 1)
for lab, y in [("in-hospital death", "died"), ("SDH surgery", "surgery"), ("discharged home", "home")]:
    d = uni.dropna(subset=[y])
    keep(f"5. {lab}", f"{lab}: age only", or_ci(logit(f"{y} ~ female + age", d)), len(d))
    keep(f"5. {lab}", f"{lab}: + thickness + clinical", or_ci(logit(f"{y} ~ female + {SPL} + {ADJ}", d)), len(d))
    keep(f"5. {lab}", f"{lab}: + thickness + shift >= 5 mm + clinical", or_ci(logit(f"{y} ~ female + {SPL} + shift5 + {ADJ}", d)), len(d))
red = logit(f"surgery ~ female + thick + {SPL} + shift5 + {ADJ}", uni)
full = logit(f"surgery ~ female * thick + {SPL} + shift5 + {ADJ}", uni)
keep("5. SDH surgery", "sex x thickness interaction (same mm thresholds?)", lr_p(full, red))
full = logit(f"surgery ~ female * shift5 + {SPL} + {ADJ}", uni)
red = logit(f"surgery ~ female + shift5 + {SPL} + {ADJ}", uni)
keep("5. SDH surgery", "sex x shift interaction", lr_p(full, red))
print("\nSurgery by thickness, women vs men"); print(bins[["women: surgery", "men: surgery"]].to_string())

# ---- 6. sensitivity ------------------------------------------------------------------------------------------
print("\n=== 6. Sensitivity: OR shift >= 5 mm, women vs men ===")
keep("6. sensitivity", "any laterality (incl. bilateral), + laterality",
     or_ci(logit(f"shift5 ~ female + age + {SPL} + C(acute) + C(laterality)", anyl)), len(anyl))
if "phenotype" in uni:
    g = uni[uni.phenotype.notna()].assign(phenotype=lambda d: np.asarray(d.phenotype.astype(str), dtype=object))
    keep("6. sensitivity", "+ phenotype", or_ci(logit(f"shift5 ~ female + age + {SPL} + C(acute) + C(phenotype)", g)), len(g))
keep("6. sensitivity", "+ anticoagulant, antiplatelet, Charlson, FI-Lab",
     or_ci(logit(f"shift5 ~ female + {SPL} + {ADJ}", uni)), len(uni))

pd.DataFrame(RESULTS).to_csv(OUT / "sexme_results.csv", index=False)

# ---- figure --------------------------------------------------------------------------------------------------
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
mid = {"1-5": 3, "6-10": 8, "11-15": 13, "16-20": 18, "21-25": 23, "26-30": 28, ">30": 33}
for sx, col, val in (("women", "#B8337A", 1), ("men", "#2F6DB5", 0)):
    g = uni[uni.female == val]
    for k, (yv, a) in enumerate([("shift5", ax[0]), ("surgery", ax[1])]):
        obs = g.groupby("tbin", observed=True)[yv].agg(["mean", "size"])
        obs = obs[obs["size"] >= 20]
        a.plot([mid[b] for b in obs.index], 100 * obs["mean"], "o", color=col, alpha=.7)
    if cw is not None:
        c = cw if val == 1 else cm_
        ax[0].plot(GRID[grid_ok], c[grid_ok], "-", color=col, label=f"{sx} (n={len(g):,})")
ax[0].set(xlabel="SDH thickness, mm", ylabel="% with midline shift >= 5 mm",
          title="Midline shift by thickness\n(dots observed, lines adjusted for age and acuity)")
ax[1].set(xlabel="SDH thickness, mm", ylabel="% with SDH surgery", title="Surgery by thickness (observed)")
if cw is not None: ax[0].legend(loc="upper left", fontsize=9)
for a in ax: a.set_ylim(0, 100); a.grid(alpha=.3)
plt.tight_layout(); plt.savefig(OUT / "sexme_figure.png", dpi=200)
print("\nSaved: sexme_table1.csv, sexme_results.csv, sexme_bins.csv, sexme_figure.png")
print("""How to read:
 2. OR > 1: at the same thickness, women more often have shift >= 5 mm (less room). The 50% thickness tells you
    how many mm smaller a hematoma in a woman is when it produces the same shift.
 3. + mm: extra mm of shift in women at the same thickness.
 4. Gap present under 65 -> skull size; gap only in older ages -> atrophy difference.
 5. If OR for death/surgery moves to ~1 once shift is added, outcomes track shift, not thickness.
    A sex x thickness interaction for surgery suggests mm-based thresholds act differently by sex.""")
