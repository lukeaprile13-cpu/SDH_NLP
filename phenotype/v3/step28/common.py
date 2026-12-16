# =====================================================================
# STEP 28 - shared code for the robustness scripts (pre-specified analysis plan)
# Paths, the clustering inputs (same scaling as step 9 setup), fitting, naming, matching, privacy helpers.
# Environment variables (only for testing / speed): STEP28_OUT, STEP28_DATA, STEP28_MODE (rehearsal | final),
#   STEP28_JOBS (parallel fits, default 4)
# =====================================================================
import os, warnings
import numpy as np, pandas as pd
import pyarrow.parquet as pq
from pathlib import Path
from scipy import stats
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score
warnings.filterwarnings("ignore")

DATA = Path(os.environ.get("STEP28_DATA", "/mnt/nfs/project/subdural_hematoma_endotypes/gemini_sdh_cohort_v1"))
OUT = Path(os.environ.get("STEP28_OUT", "/mnt/nfs/home/sdh_endotypes/sdh_phenotype_outputv2"))
MODE = os.environ.get("STEP28_MODE", "rehearsal")          # rehearsal = fewer starts / samples, to test the code
JOBS = int(os.environ.get("STEP28_JOBS", "4"))
FINAL = MODE == "final"
K = 4
STARTS = 50 if FINAL else 10                               # random starts per fit (plan: 50)
pd.set_option("display.width", 250, "display.max_rows", 300, "display.max_colwidth", 60)

LABS = ["inr", "aptt", "platelets", "hemoglobin", "rdw", "wbc", "lymphocytes", "creatinine", "sodium", "glucose"]
LOG = ["inr", "aptt", "platelets", "wbc", "lymphocytes", "creatinine", "glucose"]
CT = ["thickness_level", "mass_effect_level", "laterality", "acuity", "parafalcine_sdh", "tentorial_sdh", "sah",
      "brain_bleed_or_contusion", "ivh", "fracture_level", "brain_background"]
CAT = ["charlson_group"] + CT                              # 10 labs + Charlson + 11 CT features = 22 inputs
SEX_STD, SEX_LABS = True, ["hemoglobin", "creatinine"]
RENAME = {"elderly, large isolated SDH": "older, large isolated SDH", "coagulopathic, multimorbid": "multimorbid",
          "blood cancer / marrow": "low platelets / marrow"}
REF = "older, large isolated SDH"
ORDER = [REF, "young TBI / polytrauma", "multimorbid", "small, low-risk SDH"]
SHORT = {REF: "older large", "young TBI / polytrauma": "young TBI", "multimorbid": "multimorbid",
         "small, low-risk SDH": "small SDH"}


# ---- privacy and printing -------------------------------------------------------------------------------
def hide(n):
    n = int(n); return f"{n:,}" if n >= 6 or n == 0 else "<6"
def pct(s):
    s = pd.Series(s).dropna().astype(bool); n = int(s.sum())
    return "-" if not len(s) else (f"{100 * n / len(s):.0f}%" if n >= 6 or n == 0 else "<6")
def npct(s):
    s = pd.Series(s).dropna().astype(bool); n, N = int(s.sum()), len(s)
    return "-" if not N else (f"{n:,} ({100 * n / N:.0f}%)" if n >= 6 or n == 0 else "<6")
def med(s, d=1):
    s = pd.to_numeric(pd.Series(s), errors="coerce").dropna()
    return f"{s.median():.{d}f} ({s.quantile(.25):.{d}f}-{s.quantile(.75):.{d}f})" if len(s) >= 6 else "-"
def num(s):
    """plain numpy float64 (old statsmodels / patsy fail on pandas nullable types)"""
    return pd.to_numeric(pd.Series(np.asarray(s, dtype=object)), errors="coerce").astype("float64").values
def header(title):
    print("\n" + "=" * 100 + f"\n{title}\n" + "=" * 100, flush=True)
def save(df, name):
    df.to_csv(OUT / f"step28_{name}.csv", index=False); print(f"  saved: step28_{name}.csv")
def find(name):
    for fp in (DATA / f"{name}.parquet", DATA / "raw" / f"{name}.parquet"):
        if fp.exists(): return fp
def read(name, cols=None):
    """read an OUT parquet, only the columns that exist"""
    fp = OUT / f"{name}.parquet"
    if cols is not None:
        have = pq.ParquetFile(fp).schema_arrow.names
        cols = [c for c in cols if c in have]
    d = pd.read_parquet(fp, columns=cols)
    if "pid" in d.columns: d["pid"] = d.pid.astype(str)
    if "genc_id" in d.columns: d["genc_id"] = d.genc_id.astype(str)
    return d


# ---- master results table (every estimate with its sample, model and covariates) -------------------------
MASTER = []
def record(analysis, outcome, sample, n, reference, covariates, model, term, est, lo, hi, p, scale="OR"):
    MASTER.append({"analysis": analysis, "outcome": outcome, "sample": sample, "n": n, "reference": reference,
                   "covariates": covariates, "model": model, "term": term, "scale": scale,
                   "estimate": round(est, 3) if pd.notna(est) else np.nan,
                   "ci_low": round(lo, 3) if pd.notna(lo) else np.nan,
                   "ci_high": round(hi, 3) if pd.notna(hi) else np.nan, "p": p})
def save_master(tag):
    if MASTER: save(pd.DataFrame(MASTER), f"master_{tag}")


# ---- clustering inputs (identical to step 9 setup) ------------------------------------------------------
def add_sex(x):
    if "sex_std" in x.columns: return x
    s = read("FINAL_clustering_table_nlp", ["pid", "sex"])
    s["sex_std"] = s.sex.astype(str).str.upper().str[:1].where(lambda v: v.isin(["F", "M"]), "unknown")
    x = x.copy(); x["pid"] = x.pid.astype(str)
    return x.merge(s[["pid", "sex_std"]], on="pid", how="left").fillna({"sex_std": "unknown"})

def _tr(s, c):
    v = pd.Series(num(s), index=s.index)
    return np.log1p(v.clip(lower=0)) if c in LOG else v

def std_labs(g, ref=None, labs=LABS):
    """labs for patients g standardized with the means / SDs of ref (default g); SEX_LABS within sex"""
    ref = g if ref is None else ref
    X = pd.DataFrame(index=g.index)
    for c in labs:
        v, r = _tr(g[c], c), _tr(ref[c], c)
        z = (v - r.mean()) / r.std()
        if SEX_STD and c in SEX_LABS:
            for sx in ("F", "M"):
                rs, m = r[(ref.sex_std == sx).to_numpy()], (g.sex_std == sx).to_numpy()
                if rs.notna().sum() > 10:
                    z[m] = (v[m] - rs.mean()) / rs.std()
        X[c] = z
    return X

def load_inputs():
    """step 8 table restricted to an SDH described on CT (the clustering cohort), with sex for scaling"""
    x = read("step8_clustering_inputs")
    x = x[(x.laterality != "not described") | (num(x.thickness_level) > 0) | (x.acuity != "not described") |
          (x.parafalcine_sdh == "yes") | (x.tentorial_sdh == "yes")].reset_index(drop=True)
    x = add_sex(x)
    for c in CAT:
        x[c] = np.asarray(x[c].astype(str), dtype=object)
    CATMAP.update({c: sorted(x[c].unique()) for c in CAT})   # fixed coding, so subsets and new patients match
    return x

CATMAP = {}
def catmap():
    """the fixed category coding; rebuilt from step 8 in parallel workers (they re-import this module)"""
    if not CATMAP:
        load_inputs()
    return CATMAP
def encode(g, labs=LABS, cats=CAT, ref=None, extra_cont=None):
    """StepMix data + descriptor. labs standardized on ref (default g); categories coded with the fixed CATMAP.
    extra_cont: dict name -> already-scaled numeric Series (index aligned with g)"""
    from stepmix.utils import get_mixed_descriptor
    X = std_labs(g, ref, labs) if labs else pd.DataFrame(index=g.index)
    cont = list(labs)
    for k_, v in (extra_cont or {}).items():
        X[k_] = np.asarray(v, dtype=float); cont.append(k_)
    cats = [c for c in cats if g[c].nunique() > 1]       # an input that does not vary is dropped
    for c in cats:
        X[c] = pd.Categorical(g[c].astype(str), categories=catmap().get(c) or sorted(g[c].astype(str).unique())).codes
    kw = {}
    if cont: kw["continuous_nan"] = cont
    if cats: kw["categorical_nan"] = cats
    return get_mixed_descriptor(X, **kw)

def fit(data, desc, k=K, starts=None, seed=42):
    from stepmix.stepmix import StepMix
    m = StepMix(n_components=k, measurement=desc, n_init=starts or STARTS, random_state=seed, verbose=0,
                progress_bar=0)
    m.fit(data)
    return m

def loglik(m, data):
    return float(m.score(data) * len(data))

def parallel(fn, items):
    """run fn over items, in parallel when joblib is available"""
    try:
        from joblib import Parallel, delayed
        return Parallel(n_jobs=JOBS)(delayed(fn)(i) for i in items)
    except ImportError:
        return [fn(i) for i in items]


# ---- names, matching, agreement ------------------------------------------------------------------------
def main_labels():
    """the current phenotype of each clustered patient (step 14c names) + assignment probability (step 10)"""
    n = pd.read_csv(OUT / "step14c_phenotype_names.csv", dtype={"pid": str}).replace(RENAME)
    c = pd.read_csv(OUT / "step10_classes.csv", dtype={"pid": str})[["pid", "prob"]]
    return n.merge(c, on="pid", how="left")

def name_by_rule(g, labels, rule="new"):
    """name the groups of `labels` (array aligned with g) from their profile only (no outcomes).
    new rule: young TBI = highest SAH share; multimorbid = highest median RDW of the rest;
              of the last two, older large = higher share with thickness >= 10 mm; small SDH = the other.
    old rule (step 14c): third step uses the highest share with thickness NOT measured -> small SDH."""
    d = pd.DataFrame({"lab": np.asarray(labels), "sah": (g.sah.astype(str) == "yes").values,
                      "rdw": num(g.rdw), "thick": num(g.thickness_level)})
    prof = d.groupby("lab").agg(sah=("sah", "mean"), rdw=("rdw", "median"),
                                big=("thick", lambda s: (s >= 2).mean()), nm=("thick", lambda s: (s == 0).mean()))
    left = list(prof.index)
    if len(left) != 4:
        return {l: f"group {l}" for l in left}
    tbi = prof.loc[left, "sah"].idxmax(); left.remove(tbi)
    mm = prof.loc[left, "rdw"].idxmax(); left.remove(mm)
    if rule == "new":
        old = prof.loc[left, "big"].idxmax()
    else:
        old = [l for l in left if l != prof.loc[left, "nm"].idxmax()][0]
    small = [l for l in left if l != old][0]
    return {tbi: "young TBI / polytrauma", mm: "multimorbid", old: REF, small: "small, low-risk SDH"}

def match_to(ref_names, labels):
    """map each new label to the reference name it overlaps most, one-to-one (Hungarian); no outcomes used"""
    ref_names, labels = np.asarray(ref_names, dtype=object), np.asarray(labels)
    tab = pd.crosstab(labels, ref_names)
    r, c = linear_sum_assignment(-tab.values)
    mp = {tab.index[i]: tab.columns[j] for i, j in zip(r, c)}
    return np.array([mp.get(l, "unmatched") for l in labels], dtype=object)

def jaccard(a, b, name):
    a, b = np.asarray(a) == name, np.asarray(b) == name
    u = (a | b).sum()
    return (a & b).sum() / u if u else np.nan

def agreement(ref_names, new_names):
    out = {"ARI": adjusted_rand_score(ref_names, new_names)}
    for nm in ORDER:
        out[f"Jaccard {SHORT[nm]}"] = jaccard(ref_names, new_names, nm)
    return out


# ---- outcome table and models -------------------------------------------------------------------------
def outcome_table():
    """one row per clustered patient: phenotype, age, sex, hospital, year, outcomes (as plain floats)"""
    t = main_labels()
    f = read("FINAL_clustering_table_nlp", ["pid", "age", "sex"])
    oc = read("step4_outcomes_clean")
    h = read("step4_clustering_table", ["pid", "hospital_num"])
    s = read("step4f_ct_surgery_flags", ["pid", "sdh_surgery_code"])
    t = t.merge(f, on="pid", how="left").merge(oc, on="pid", how="left").merge(h, on="pid", how="left") \
         .merge(s, on="pid", how="left")
    t["age"] = num(t.age)
    t["female"] = (t.sex.astype(str).str.upper().str[:1] == "F").astype(float)
    t["hospital"] = np.asarray(t.hospital_num.astype(str), dtype=object)
    t["year"] = pd.to_datetime(t.baseline_time_zero, errors="coerce").dt.year
    b = lambda c: num(t[c].astype("boolean")) if c in t.columns else np.full(len(t), np.nan)
    t["died"] = np.nan_to_num(b("inpatient_death"))
    t["icu"], t["home"] = b("icu_admission"), b("discharged_home")
    t["surgery"] = np.nan_to_num(b("sdh_surgery_code"))
    t["readmit90"] = b("readmit_90d")
    t["los"] = num(t.los_days)
    t["phenotype"] = np.asarray(t.phenotype.astype(str), dtype=object)
    return t

def logit(formula, d):
    import statsmodels.formula.api as smf
    for kw in ({}, {"method": "bfgs", "maxiter": 3000}):
        try:
            m = smf.logit(formula, data=d).fit(disp=0, **kw)
            if np.isfinite(m.llf): return m
        except Exception:
            pass
    return None

def or_table(d, group, y="died", covars="age + female", label="", ref=REF):
    """ORs for each group vs ref, adjusted for covars. Returns {group: 'OR (lo-hi)'} and records them."""
    d = d[[group, y] + [c.strip() for c in covars.replace("C(", "").replace(")", "").split("+") if c.strip()]].dropna()
    d = d.copy(); d[group] = np.asarray(d[group].astype(str), dtype=object)
    if d[y].sum() < 10 or ref not in set(d[group]):
        return {}
    m = logit(f"{y} ~ C({group}, Treatment('{ref}')) + {covars}", d)
    res = {}
    if m is None: return res
    ci = m.conf_int()
    for term in m.params.index:
        if term.startswith(f"C({group}"):
            nm = term.split("[T.")[-1].rstrip("]")
            est, lo, hi = np.exp(m.params[term]), np.exp(ci.loc[term, 0]), np.exp(ci.loc[term, 1])
            res[nm] = f"{est:.2f} ({lo:.2f}-{hi:.2f})"
            if label:
                record(label, y, f"{len(d):,} patients", len(d), ref, covars, "logistic", nm, est, lo, hi,
                       m.pvalues[term])
    return res

def wilson(k, n, z=1.96):
    if n == 0: return np.nan, np.nan
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h

def thickness_mm():
    """largest SDH thickness in mm from the NLP columns (cm x 10); NaN when no number was reported"""
    cols = ["ct_L_thickness_mm", "ct_R_thickness_mm", "ct_L_thickness_cm", "ct_R_thickness_cm"]
    f = read("FINAL_clustering_table_nlp", ["pid"] + cols)
    vals = []
    for c in cols:
        if c in f.columns:
            v = pd.Series(num(f[c]), index=f.index) * (10 if c.endswith("_cm") else 1)
            vals.append(v.where((v > 0) & (v <= 50)))       # > 50 mm = extraction error (step 8 rule)
    mm = pd.concat(vals, axis=1).max(axis=1) if vals else pd.Series(np.nan, index=f.index)
    return pd.Series(mm.values, index=f.pid.values)
