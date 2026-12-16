# =====================================================================
# STEP 28 D - PROGNOSTIC VALUE (cross-validated), AGE BANDS, ASSIGNMENT CERTAINTY
#   python d_prognostic.py            all parts          python d_prognostic.py 8     one part
# Part 8 (+14): 5-fold cross-validation; the SAME folds for every model. Inside each training fold:
#   lab scaling, the latent class model (K = 4, STARTS starts), the phenotype names (profile rule, no outcomes),
#   imputation, and the bedside classifier are all fitted on the training patients only; held-out patients are
#   assigned by the frozen training model.
#   Model 1 age + sex                      Model 2 + Charlson + CT (thickness, mass effect, acuity, laterality)
#   Model 3 Model 2 + phenotype            Model 4 all 22 clustering inputs + age + sex (full-information benchmark)
#   Model 5 phenotype + age + sex          Model 6 Model 4 + phenotype (does the label add beyond its own inputs?)
#   Model 7 bedside-classifier phenotype + age + sex (classifier trained on the training fold's phenotypes)
#   Outcomes: in-hospital death, ICU admission, discharge home. Reported: out-of-fold AUC with 95% CI (bootstrap),
#   AUC differences with 95% CI, calibration intercept and slope, Brier score; calibration plot for death.
# Part 11: within age bands (<65, 65-79, 80+): death ORs by phenotype, apparent AUC gain Model 3 vs 2, interaction test.
# Part 14b: assignment certainty: death ORs in patients with assignment probability >= 0.8 vs < 0.8.
# =====================================================================
import sys
import numpy as np, pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, brier_score_loss
from common import *

PARTS = set(sys.argv[1:]) or {"8", "11", "14b"}
NBOOT = 1000 if FINAL else 200
x = load_inputs()
lab = main_labels()
x = x.merge(lab[["pid", "phenotype", "prob"]], on="pid", how="inner")
t = outcome_table()
x = x.merge(t[["pid", "age", "female", "died", "icu", "home"]], on="pid", how="left").reset_index(drop=True)
x = x[x.age.notna()].reset_index(drop=True)
print(f"Patients: {len(x):,} | mode {MODE} | {STARTS} starts per fold | {NBOOT} bootstrap resamples")
OUTCOMES = {"died": "in-hospital death", "icu": "ICU admission", "home": "discharged home"}
CTX = ["charlson_group", "thickness_level", "mass_effect_level", "acuity", "laterality"]


def bedside(d):
    """the step 22 bedside variables (plain numbers)"""
    V = pd.DataFrame(index=d.index)
    V["age"] = d.age
    for c in ["inr", "aptt", "platelets", "hemoglobin", "rdw", "creatinine", "wbc", "glucose", "sodium"]:
        V[c] = num(d[c])
        if c in LOG: V[c] = np.log1p(V[c].clip(lower=0))
    V["SAH on CT"] = (d.sah == "yes").astype(float)
    V["contusion / brain bleed on CT"] = (d.brain_bleed_or_contusion == "yes").astype(float)
    V["skull fracture on CT"] = (num(d.fracture_level) >= 2).astype(float)
    V["SDH thickness level (0 = not measured)"] = num(d.thickness_level)
    V["mass effect level"] = num(d.mass_effect_level)
    V["Charlson 3+"] = (d.charlson_group == "3+").astype(float)
    return V

def classifier_vars():
    f = OUT / "step22_classifier.csv"
    if f.exists():
        c = pd.read_csv(f)
        r = c[c.model.astype(str).str.contains("four|phenotype", case=False)]
        if len(r):
            v = [s.strip() for s in str(r.variables.iloc[0]).split(" + ")]
            if all(s in bedside(x.head(5)).columns for s in v): return v
    return ["rdw", "SAH on CT", "inr", "SDH thickness level (0 = not measured)", "age", "contusion / brain bleed on CT"]

def design(d, tr_idx, cols_num, cols_cat, phen=None):
    """numeric (median-imputed with TRAINING medians + missing flags) + dummies (+ phenotype dummies)"""
    M = pd.DataFrame(index=d.index)
    for c in cols_num:
        v = pd.Series(num(d[c]), index=d.index)
        if c in LOG: v = np.log1p(v.clip(lower=0))
        if v.isna().any():
            M[c + "_missing"] = v.isna().astype(float)
        M[c] = v.fillna(v.iloc[tr_idx].median())
    for c in cols_cat:
        M = M.join(pd.get_dummies(d[c].astype(str), prefix=c, drop_first=True).astype(float))
    if phen is not None:
        M = M.join(pd.get_dummies(pd.Series(phen, index=d.index).astype(str), prefix="phen").astype(float)
                   .drop(columns=f"phen_{REF}", errors="ignore"))
    return M

def lr():
    return LogisticRegression(C=10.0, max_iter=5000)

def calib(y, p):
    import statsmodels.api as sm
    p = np.clip(p, 1e-6, 1 - 1e-6); lp = np.log(p / (1 - p))
    try:
        slope = sm.GLM(y, sm.add_constant(lp), family=sm.families.Binomial()).fit().params[1]
        inter = sm.GLM(y, np.ones((len(y), 1)), family=sm.families.Binomial(), offset=lp).fit().params[0]
    except Exception:
        slope = inter = np.nan
    return inter, slope


# =========================================================================================================
if "8" in PARTS:
    header("PART 8. Prognostic value, 5-fold cross-validation (clustering refitted inside every training fold)")
    CV = list(StratifiedKFold(5, shuffle=True, random_state=28).split(x, x.died.astype(int)))
    CLS_VARS = classifier_vars()
    print("Bedside classifier variables:", ", ".join(CLS_VARS))
    V = bedside(x)
    phen_oof = np.empty(len(x), dtype=object); cls_oof = np.empty(len(x), dtype=object)
    PRED = {o: {m: np.full(len(x), np.nan) for m in range(1, 8)} for o in OUTCOMES}
    acc_rows = []
    def fold(i):
        tr, te = CV[i]
        g_tr = x.iloc[tr].reset_index(drop=True)
        d_tr, desc_tr = encode(g_tr)
        m = fit(d_tr, desc_tr, seed=100 + i)
        lab_tr = m.predict(d_tr); names = name_by_rule(g_tr, lab_tr)
        d_te, _ = encode(x.iloc[te].reset_index(drop=True), ref=g_tr)
        ph_tr = np.array([names[l] for l in lab_tr], dtype=object)
        ph_te = np.array([names[l] for l in m.predict(d_te)], dtype=object)
        return i, ph_tr, ph_te
    folds = parallel(fold, range(5))
    for i, ph_tr, ph_te in sorted(folds, key=lambda r: r[0]):
        tr, te = CV[i]
        phen = np.empty(len(x), dtype=object); phen[tr] = ph_tr; phen[te] = ph_te
        phen_oof[te] = ph_te
        # bedside classifier: trained on the training fold's phenotypes
        sc = StandardScaler().fit(V.iloc[tr][CLS_VARS].fillna(V.iloc[tr][CLS_VARS].median()))
        Vf = V[CLS_VARS].fillna(V.iloc[tr][CLS_VARS].median())
        clf = LogisticRegression(max_iter=5000).fit(sc.transform(Vf.iloc[tr]), ph_tr)
        cls_ = np.empty(len(x), dtype=object)
        cls_[tr] = clf.predict(sc.transform(Vf.iloc[tr])); cls_[te] = clf.predict(sc.transform(Vf.iloc[te]))
        cls_oof[te] = cls_[te]
        acc_rows.append({"fold": i + 1, "classifier accuracy (held-out)": round((cls_[te] == ph_te).mean(), 3),
                         "largest-group share": round(pd.Series(ph_te).value_counts(normalize=True).max(), 3)})
        X1 = design(x, tr, ["age", "female"], [])
        X2 = design(x, tr, ["age", "female"], CTX)
        X3 = design(x, tr, ["age", "female"], CTX, phen)
        X4 = design(x, tr, ["age", "female"] + LABS, CAT)
        X5 = design(x, tr, ["age", "female"], [], phen)
        X6 = design(x, tr, ["age", "female"] + LABS, CAT, phen)
        X7 = design(x, tr, ["age", "female"], [], cls_)
        for o in OUTCOMES:
            y = x[o].values; ok = ~pd.isna(y)
            tr_ok, te_ok = tr[ok[tr]], te[ok[te]]
            for k_, X in zip(range(1, 8), [X1, X2, X3, X4, X5, X6, X7]):
                sc_ = StandardScaler().fit(X.iloc[tr_ok])
                mdl = lr().fit(sc_.transform(X.iloc[tr_ok]), y[tr_ok].astype(int))
                PRED[o][k_][te_ok] = mdl.predict_proba(sc_.transform(X.iloc[te_ok]))[:, 1]
        print(f"  fold {i + 1} done", flush=True)
    acc = pd.DataFrame(acc_rows)
    print("\nBedside classifier: held-out agreement with the fold's own phenotypes ('largest-group share' = always"
          " guessing the biggest group):")
    print(acc.to_string(index=False))
    MODELS = {1: "1 age + sex", 2: "2 + Charlson + CT", 3: "3 Model 2 + phenotype", 4: "4 all 22 inputs + age + sex",
              5: "5 phenotype + age + sex", 6: "6 Model 4 + phenotype", 7: "7 bedside classifier + age + sex"}
    PAIRS = [(3, 2), (5, 1), (6, 4), (4, 5), (5, 2), (7, 5)]
    rows, drows = [], []
    rng = np.random.default_rng(8)
    for o, oname in OUTCOMES.items():
        y = x[o].values; ok = ~pd.isna(y); yy = y[ok].astype(int)
        P = {k_: PRED[o][k_][ok] for k_ in MODELS}
        boots = {k_: [] for k_ in MODELS}
        for _ in range(NBOOT):
            idx = rng.integers(0, len(yy), len(yy))
            if yy[idx].min() == yy[idx].max(): continue
            for k_ in MODELS: boots[k_].append(roc_auc_score(yy[idx], P[k_][idx]))
        for k_ in MODELS:
            a = roc_auc_score(yy, P[k_]); b = np.array(boots[k_])
            inter, slope = calib(yy, P[k_])
            rows.append({"outcome": oname, "model": MODELS[k_], "AUC": round(a, 3),
                         "95% CI": f"{np.quantile(b, .025):.3f}-{np.quantile(b, .975):.3f}",
                         "calibration intercept": round(inter, 2), "calibration slope": round(slope, 2),
                         "Brier": round(brier_score_loss(yy, P[k_]), 4)})
            record("8 prognostic CV", o, "clustered cohort, 5-fold out-of-fold", int(ok.sum()), "-",
                   MODELS[k_], "logistic (L2, C=10)", "AUC", a, np.quantile(b, .025), np.quantile(b, .975), np.nan, "AUC")
        for a_, b_ in PAIRS:
            dlt = np.array(boots[a_]) - np.array(boots[b_])
            est = roc_auc_score(yy, P[a_]) - roc_auc_score(yy, P[b_])
            drows.append({"outcome": oname, "comparison": f"Model {a_} - Model {b_}", "AUC difference": round(est, 3),
                          "95% CI": f"{np.quantile(dlt, .025):+.3f} to {np.quantile(dlt, .975):+.3f}"})
    tab, dtab = pd.DataFrame(rows), pd.DataFrame(drows)
    print("\nOut-of-fold performance (calibration: intercept 0 and slope 1 = perfect):")
    print(tab.to_string(index=False))
    print("\nAUC differences (paired bootstrap):")
    print(dtab.to_string(index=False))
    print("\nReading (pre-specified, reported whatever the result): 6 vs 4 = does the label add beyond its own inputs;"
          "\n5 vs 4 = how much a 4-group summary keeps; 7 vs 5 = does the bedside label keep the prognostic value.")
    save(tab, "8_prognostic_cv"); save(dtab, "8_auc_differences"); save(acc, "8_classifier_accuracy")
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        y = x.died.values.astype(int)
        fig, ax = plt.subplots(figsize=(5.5, 5.5))
        for k_, col in [(2, "#9a9a9a"), (3, "#4C78A8"), (4, "#E45756"), (6, "#54A24B")]:
            p = PRED["died"][k_]; q = pd.qcut(p, 10, labels=False, duplicates="drop")
            d = pd.DataFrame({"p": p, "y": y, "q": q}).groupby("q").agg(p=("p", "mean"), y=("y", "mean"), n=("y", "size"))
            d = d[d.n >= 6]
            ax.plot(d.p, d.y, "o-", color=col, label=MODELS[k_], ms=4)
        ax.plot([0, 1], [0, 1], "k--", lw=.8); lim = max(.05, np.nanmax(PRED["died"][3]) * 1.05)
        ax.set_xlim(0, lim); ax.set_ylim(0, lim)
        ax.set_xlabel("predicted risk of in-hospital death (decile mean)"); ax.set_ylabel("observed")
        ax.legend(fontsize=8, frameon=False); ax.set_title("Calibration, out-of-fold", fontsize=10)
        fig.tight_layout(); fig.savefig(OUT / "step28_8_calibration_death.png", dpi=200)
        print("  saved: step28_8_calibration_death.png")
    except Exception as e:
        print(f"  calibration plot skipped: {e}")


# =========================================================================================================
if "11" in PARTS:
    header("PART 11. Age dependence (current phenotypes; apparent, in-sample)")
    import statsmodels.formula.api as smf
    d = x.copy()
    d["band"] = np.asarray(pd.cut(d.age, [0, 64.99, 79.99, 200], labels=["<65", "65-79", "80+"]).astype(str), dtype=object)
    for c in CTX: d[c] = np.asarray(d[c].astype(str), dtype=object)
    rows = []
    for b in ["<65", "65-79", "80+"]:
        g = d[d.band == b]
        ors = or_table(g, "phenotype", "died", "age + female", f"11 age band {b}")
        f2 = "died ~ age + female + " + " + ".join(f"C({c})" for c in CTX)
        m2, m3 = logit(f2, g), logit(f2 + f" + C(phenotype, Treatment('{REF}'))", g)
        a2 = roc_auc_score(g.died, m2.predict(g)) if m2 is not None else np.nan
        a3 = roc_auc_score(g.died, m3.predict(g)) if m3 is not None else np.nan
        rows.append({"age band": b, "patients": hide(len(g)), "died": pct(g.died),
                     **{f"OR {SHORT[p]}": ors.get(p, "-") for p in ORDER[1:]},
                     **{f"share {SHORT[p]}": pct(g.phenotype == p) for p in ORDER},
                     "AUC Model 2": round(a2, 3), "AUC Model 3": round(a3, 3), "gain": round(a3 - a2, 3)})
    tab = pd.DataFrame(rows)
    print(tab.T.to_string(header=False))
    full = logit(f"died ~ C(phenotype, Treatment('{REF}')) * C(band) + female", d)
    red = logit(f"died ~ C(phenotype, Treatment('{REF}')) + C(band) + female", d)
    if full is not None and red is not None:
        p = stats.chi2.sf(2 * (full.llf - red.llf), full.df_model - red.df_model)
        print(f"\nPhenotype x age band interaction (likelihood ratio): p = {p:.2g}  (the band ORs above are the estimates)")
    save(tab, "11_age_bands")


# =========================================================================================================
if "14b" in PARTS:
    header("PART 14b. Assignment certainty: does the phenotype-death link hold in confidently assigned patients?")
    d = x.copy(); d["prob"] = num(d.prob)
    print("Share with assignment probability < 0.8: " +
          ", ".join(f"{SHORT[p]} {pct(d[d.phenotype == p].prob < .8)}" for p in ORDER))
    hi_, lo_ = d[d.prob >= .8], d[d.prob < .8]
    o_hi = or_table(hi_, "phenotype", "died", "age + female", "14b probability >= 0.8")
    o_lo = or_table(lo_, "phenotype", "died", "age + female", "14b probability < 0.8")
    o_all = or_table(d, "phenotype", "died", "age + female")
    tab = pd.DataFrame({"phenotype": [SHORT[p] for p in ORDER[1:]], "all": [o_all.get(p, "-") for p in ORDER[1:]],
                        f"probability >= 0.8 (n={hide(len(hi_))})": [o_hi.get(p, "-") for p in ORDER[1:]],
                        f"probability < 0.8 (n={hide(len(lo_))})": [o_lo.get(p, "-") for p in ORDER[1:]]})
    print("Death OR vs older large (age + sex):")
    print(tab.to_string(index=False))
    save(tab, "14b_certainty")

save_master("d")
print("\nDone.")
