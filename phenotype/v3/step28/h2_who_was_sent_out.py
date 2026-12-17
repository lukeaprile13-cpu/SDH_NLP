# =====================================================================
# STEP 28 H2 - WHO WAS SENT OUT OF GEMINI: treated here and sent back, or sent away for treatment?
# (run after h_transfer_out.py setup files exist; uses common.py)
# For the 2,802 patients whose first episode ends "to an acute hospital" with no GEMINI stay after:
#   - was the hospital they LEFT a surgical centre? (>= CENTRE_MIN SDH surgeries in the data; no names shown)
#   - did they arrive there as a transfer from another hospital?
#   - how long were they there, ICU / surgery before leaving
#   - discharge code and receiving-institution type
# Split: "repatriation-like" = left a surgical centre, or had ICU/surgery and stayed >= 2 days
#        "sent away early"   = left a non-surgical hospital within 2 days without surgery (main treatment unseen)
# Then repeats the death / surgery / home ORs excluding ONLY the "sent away early" group.
# Counts only, <6 hidden. Output: step28_H2_sent_out_profile.csv, step28_H2_or.csv
# =====================================================================
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else ".")
from common import *
import warnings
warnings.filterwarnings("ignore")

TRANSFER_DISP = [1, 10, 20]
CENTRE_MIN = 20                      # a hospital with >= 20 SDH surgeries in the data counts as a surgical centre
COV = "age + female + C(hospital) + C(year)"
header("STEP 28 H2 - who was sent out of GEMINI")

t = outcome_table()
link = read("step3_encounter_episodes", ["pid", "genc_id", "episode_number", "arrive", "leave"])
want = ["genc_id", "hospital_num", "discharge_disposition", "dv_to_acute_care_institution_derived",
        "dv_from_acute_care_institution_derived", "transfer_institution_to_type_mns"]
enc = read("step1_encounters", want)
cols = pq.ParquetFile(OUT / "step1_encounters.parquet").schema_arrow.names
print("transfer-related columns available:", [c for c in cols if "transfer" in c.lower() or "institution" in c.lower()])
surg = read("step4c_surgery_flags_by_encounter", ["genc_id", "sdh_surgery_only"])
e = link.merge(enc.drop(columns=[c for c in ["hospital_num"] if c in link.columns and c in enc.columns]),
               on="genc_id", how="left").merge(surg, on="genc_id", how="left")
if "hospital_num" not in e.columns:
    e = e.merge(enc[["genc_id", "hospital_num"]], on="genc_id", how="left")
for c in want[1:]:
    if c not in e.columns: e[c] = np.nan
e["sdh_surgery_only"] = e.sdh_surgery_only.astype("boolean").fillna(False).astype(bool)

# surgical centres: hospitals with >= CENTRE_MIN SDH surgeries (all encounters in the data)
vol = e.groupby("hospital_num").sdh_surgery_only.sum()
centres = set(vol[vol >= CENTRE_MIN].index)
print(f"surgical centres (>= {CENTRE_MIN} SDH surgeries): {len(centres)} of {vol.size} hospitals")

e["to_acute"] = np.isin(num(e.discharge_disposition), TRANSFER_DISP) | \
                e.dv_to_acute_care_institution_derived.astype("boolean").fillna(False).astype(bool)
ep1 = e[e.episode_number == 1].sort_values(["pid", "arrive"])
first, last = ep1.groupby("pid").head(1).set_index("pid"), ep1.groupby("pid").tail(1).set_index("pid")
t["sent_out"] = t.pid.map(last.to_acute).fillna(False).astype(bool) & (t.died == 0)
t["left_centre"] = t.pid.map(last.hospital_num.isin(centres)).fillna(False).astype(bool)
t["arrived_as_transfer"] = t.pid.map(first.dv_from_acute_care_institution_derived.astype("boolean")
                                     .fillna(False).astype(bool)).fillna(False).astype(bool)
t["days_in_gemini"] = t.pid.map((last.leave - first.arrive).dt.total_seconds() / 86400)
t["code"] = t.pid.map(last.discharge_disposition)
t["to_type"] = t.pid.map(last.transfer_institution_to_type_mns)
t["early_away"] = t.sent_out & ~t.left_centre & (t.surgery == 0) & (t.days_in_gemini < 2)
t["repatriation_like"] = t.sent_out & ~t.early_away

PH = [p for p in ORDER if p in set(t.phenotype)]
rows = []
for nm, g in [("all sent out", t[t.sent_out])] + [(SHORT[p], t[t.sent_out & (t.phenotype == p)]) for p in PH]:
    rows.append({"group": nm, "patients": hide(len(g)),
                 "left a surgical centre": npct(g.left_centre),
                 "arrived at GEMINI as a transfer": npct(g.arrived_as_transfer),
                 "ICU before leaving": npct(g.icu == 1),
                 "SDH surgery before leaving": npct(g.surgery == 1),
                 "days in GEMINI, median (IQR)": med(g.days_in_gemini),
                 "left within 2 days": npct(g.days_in_gemini < 2),
                 "REPATRIATION-LIKE (centre, or ICU/surgery and >= 2 d)": npct(g.repatriation_like),
                 "SENT AWAY EARLY (non-centre, < 2 d, no surgery)": npct(g.early_away)})
prof = pd.DataFrame(rows)
print("\n1. Sent out of GEMINI: where from, and what happened before leaving")
print(prof.set_index("group").T.to_string())
save(prof, "H2_sent_out_profile")

so = t[t.sent_out]
print("\n2. Discharge code of the last stay (sent-out patients)")
vc = so.code.value_counts(dropna=False)
print(vc.map(hide).to_string())
print("\n   Receiving institution type (MNS), if recorded")
vc = so.to_type.fillna("blank").value_counts()
print(vc.map(hide).to_string())

# 3. ORs excluding only the "sent away early" patients (their main treatment happened outside GEMINI)
out_rows = []
for label, y in [("in-hospital death", "died"), ("ICU", "icu"), ("SDH surgery (code)", "surgery"),
                 ("discharged home", "home")]:
    for sc, d in [("main", t), ("excluding SENT AWAY EARLY", t[~t.early_away]),
                  ("excluding ALL sent out", t[~t.sent_out])]:
        res = or_table(d.assign(yy=num(d[y])), "phenotype", "yy", COV)
        row = {"outcome": label, "sample": sc, "patients": hide(d[y].notna().sum())}
        for p in PH[1:]:
            row[f"OR {SHORT[p]}"] = res.get(p, "-")
        out_rows.append(row)
ors = pd.DataFrame(out_rows)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 20)
print(f"\n3. Adjusted ORs vs {REF}")
print(ors.to_string(index=False))
save(ors, "H2_or")
print("\nHow to read it: if most sent-out patients are REPATRIATION-LIKE, their main treatment happened in GEMINI;"
      "\nthe unseen part is mostly recovery. SENT AWAY EARLY is the group whose treatment we miss.")
