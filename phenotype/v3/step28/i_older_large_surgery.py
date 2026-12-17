# =====================================================================
# STEP 28 I - WHY DO ONLY ~20% OF THE "OLDER, LARGE" GROUP HAVE SURGERY?
# (uses common.py; run from the folder that holds common.py)
# 1. Surgery counted 5 ways, by phenotype: code in the first episode (main), code OR a later post-op CT,
#    MMA embolization, re-operation / surgery in a later SDH episode (90 d, 365 d), any of these
# 2. Older, large group only: surgery % by bleed size, mass effect, acuity, side, age, anticoagulant,
#    palliative code, death, sent to another acute hospital, first hospital a surgical centre or not
# 3. "Textbook candidates": older large, >= 10 mm AND moderate/severe mass effect, under 90, no palliative code,
#    survived, not sent out, first hospital a surgical centre -> what share were operated?
# 4. Variation between surgical centres (range only, no hospital shown)
# Counts under 6 hidden.  Output: step28_I_surgery_definitions.csv, step28_I_older_large_surgery.csv
# =====================================================================
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else ".")
from common import *

CENTRE_MIN = 20                       # same as H2: >= 20 SDH surgeries in the data = surgical centre
header("STEP 28 I - surgery in the older, large group")

t = outcome_table()
oc = read("step4_outcomes_clean")
sf = read("step4f_ct_surgery_flags", ["pid", "sdh_surgery_code_or_ct", "later_ct_postop"])
x8 = read("step8_clustering_inputs", ["pid", "thickness_level", "mass_effect_level", "acuity", "laterality"])
keep = [c for c in ["mma_embolization", "reop_90d", "reop_365d", "discharged_to_acute_hospital"] if c in oc.columns]
t = (t.drop(columns=[c for c in keep if c in t.columns]).merge(oc[["pid"] + keep], on="pid", how="left")
     .merge(sf, on="pid", how="left").merge(x8, on="pid", how="left", suffixes=("", "_x8")))
B = lambda c: pd.Series(num(t[c].astype("boolean")), index=t.index) if c in t.columns else pd.Series(np.nan, index=t.index)
t["code_or_ct"] = B("sdh_surgery_code_or_ct").fillna(0)
t["mma"] = B("mma_embolization").fillna(0)
t["reop90"], t["reop365"] = B("reop_90d"), B("reop_365d")
t["sent_out"] = B("discharged_to_acute_hospital").fillna(0)
SRC = {"code_or_ct": "sdh_surgery_code_or_ct", "mma": "mma_embolization", "reop90": "reop_90d", "reop365": "reop_365d"}
MISSING = {k for k, v in SRC.items() if v not in t.columns}
if MISSING: print("not in the data (shown as 'n/a'):", ", ".join(SRC[k] for k in sorted(MISSING)))
t["any_by_1y"] = ((t.surgery == 1) | (t.code_or_ct == 1) | (t.mma == 1) | (t.reop365 == 1)).astype(float)

# anticoagulant at presentation (step 18 pharmacy flags, within 24 h)
fp = OUT / "step18_treatments_patients.parquet"
if fp.exists():
    tr = pd.read_parquet(fp).astype({"pid": str})
    H = " [<=24 h]"
    ac = [c for c in tr.columns if c.startswith("ANTICOAG") and c.endswith(H) and "heparin" not in c]
    tr["anticoag"] = tr[ac].fillna(False).astype(bool).any(axis=1) if ac else np.nan
    t = t.merge(tr[["pid", "anticoag"]], on="pid", how="left")
else:
    t["anticoag"] = np.nan

# palliative care code (Z51.5) and first hospital, first episode
link = read("step3_encounter_episodes", ["pid", "genc_id", "episode_number", "arrive"])
ep1 = link[link.episode_number == 1]
ours = set(ep1.genc_id)
pal = set()
for name in ["ipdiagnosis", "erdiagnosis"]:
    p = find(name)
    if p is None: continue
    cols = pq.ParquetFile(p).schema_arrow.names
    cc = next((c for c in ["diagnosis_code", "er_diagnosis_code"] if c in cols), None)
    if cc is None: continue
    for bt in pq.ParquetFile(p).iter_batches(batch_size=200_000, columns=["genc_id", cc]):
        bt = bt.to_pandas(); bt["genc_id"] = bt.genc_id.astype(str)
        bt = bt[bt.genc_id.isin(ours)]
        code = bt[cc].astype(str).str.upper().str.replace(r"[^A-Z0-9]", "", regex=True)
        pal |= set(bt.loc[code.str.startswith("Z515"), "genc_id"])
t["palliative"] = t.pid.isin(set(ep1.loc[ep1.genc_id.isin(pal), "pid"])).astype(float)

enc = read("step1_encounters", ["genc_id", "hospital_num"])
fl = read("step4c_surgery_flags_by_encounter", ["genc_id", "sdh_surgery_only"])
e = link.merge(enc, on="genc_id", how="left").merge(fl, on="genc_id", how="left")
e["sdh_surgery_only"] = e.sdh_surgery_only.astype("boolean").fillna(False).astype(bool)
vol = e.groupby("hospital_num").sdh_surgery_only.sum()
centres = set(vol[vol >= CENTRE_MIN].index)
first_h = e[e.episode_number == 1].sort_values(["pid", "arrive"]).groupby("pid").hospital_num.first()
t["first_hosp"] = t.pid.map(first_h)
t["at_centre"] = t.first_hosp.isin(centres).astype(float)
print(f"surgical centres (>= {CENTRE_MIN} SDH surgeries): {len(centres)} of {vol.size} hospitals")

PH = [p for p in ORDER if p in set(t.phenotype)]

# ---- 1. surgery, five ways -------------------------------------------------------------------------------
rows = []
for nm, col in [("SDH surgery code, first episode (MAIN)", "surgery"),
                ("code OR a later post-op CT, first episode", "code_or_ct"),
                ("MMA embolization", "mma"),
                ("surgery in a later SDH episode, 90 d (eligible only)", "reop90"),
                ("surgery in a later SDH episode, 365 d (eligible only)", "reop365"),
                ("ANY of the above by 1 year", "any_by_1y")]:
    r = {"definition": nm}
    for p in PH:
        r[SHORT[p]] = "n/a" if col in MISSING else npct(t.loc[t.phenotype == p, col].dropna() == 1)
    rows.append(r)
d1 = pd.DataFrame(rows)
print("\n1. Surgery counted different ways, by phenotype")
print(d1.to_string(index=False))
save(d1, "I_surgery_definitions")

# ---- 2. older large: who gets surgery -------------------------------------------------------------------
o = t[t.phenotype == REF].copy()
o["T"] = num(o.thickness_level); o["M"] = num(o.mass_effect_level)
o["age_band"] = pd.cut(o.age, [0, 69.99, 79.99, 89.99, 200], labels=["<70", "70-79", "80-89", "90+"]).astype(str)
splits = [
    ("thickness level (0 = not measured, 2+ = >= 10 mm)", o["T"].astype("Int64").astype(str)),
    ("mass effect level (2+ = moderate / severe)", o["M"].astype("Int64").astype(str)),
    ("acuity", o.acuity.astype(str)),
    ("laterality", o.laterality.astype(str)),
    ("age band", o.age_band),
    ("anticoagulant at presentation", o.anticoag.map({True: "yes", False: "no", 1: "yes", 0: "no"}).fillna("unknown")),
    ("palliative care code (Z51.5)", o.palliative.map({1.0: "yes", 0.0: "no"})),
    ("died in hospital", o.died.map({1.0: "yes", 0.0: "no"})),
    ("sent to another acute hospital", o.sent_out.map({1.0: "yes", 0.0: "no"})),
    ("first hospital a surgical centre", o.at_centre.map({1.0: "yes", 0.0: "no"})),
]
rows = []
for nm, g in splits:
    for lev in sorted(g.dropna().unique(), key=str):
        m = (g == lev).values
        rows.append({"split": nm, "level": lev, "patients": hide(m.sum()),
                     "surgery code": npct(o.surgery[m] == 1), "code or later post-op CT": npct(o.code_or_ct[m] == 1),
                     "any by 1 year": npct(o.any_by_1y[m] == 1)})
d2 = pd.DataFrame(rows)
print(f"\n2. Older, large group ({hide(len(o))} patients): surgery by patient and bleed")
print(d2.to_string(index=False))
save(d2, "I_older_large_surgery")

# ---- 3. textbook candidates ------------------------------------------------------------------------------
c = o[(o["T"] >= 2) & (o["M"] >= 2) & (o.age < 90) & (o.palliative == 0) & (o.died == 0) & (o.sent_out == 0)
      & (o.at_centre == 1)]
print("\n3. 'Textbook' candidates: >= 10 mm, moderate/severe mass effect, under 90, no palliative code,")
print("   survived, not sent out, first hospital a surgical centre")
print(f"   patients {hide(len(c))}   surgery code {npct(c.surgery == 1)}   code or CT {npct(c.code_or_ct == 1)}"
      f"   any by 1 year {npct(c.any_by_1y == 1)}")
print(f"   acuity among them: " + ", ".join(f"{k} {hide(v)}" for k, v in c.acuity.astype(str).value_counts().items()))

# ---- 4. variation between surgical centres (range only) ---------------------------------------------------
oc_ = o[o.at_centre == 1].groupby("first_hosp").agg(n=("pid", "size"), s=("surgery", "mean"))
oc_ = oc_[oc_.n >= 30]
if len(oc_) >= 3:
    print(f"\n4. Surgery in the older, large group across {len(oc_)} surgical centres with >= 30 such patients:")
    print(f"   lowest {100 * oc_.s.min():.0f}%   median {100 * oc_.s.median():.0f}%   highest {100 * oc_.s.max():.0f}%"
          "   (range only; no hospital shown)")
print("\nHow to read it: if 'any by 1 year' is much higher than the code, surgery is being missed by the main"
      "\ndefinition. If textbook candidates at centres are mostly operated, the low overall rate reflects who is in"
      "\nthe group (chronic, frail, palliative, small-ish bleeds), not missing data.")
