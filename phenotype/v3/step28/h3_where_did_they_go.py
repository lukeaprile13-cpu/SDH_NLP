# STEP 28 H3 - WHERE DID THE "SENT OUT" PATIENTS GO?  rehab / continuing care vs another ACUTE hospital,
# and was that acute hospital a GEMINI hospital?  Then the outcome ORs with only the truly-lost patients.
from common import *
import warnings
warnings.filterwarnings("ignore")

TRANSFER_DISP = [1, 10, 20]
COV = "age + female + C(hospital) + C(year)"
TYPES = {"AT": "acute hospital", "GR": "rehab", "SR": "rehab", "CR": "complex continuing care",
         "AM": "other", "MH": "other", "NH": "other", "HF": "other", "HC": "other"}
header("STEP 28 H3 - where did the sent-out patients go?")

t = outcome_table()
link = read("step3_encounter_episodes", ["pid", "genc_id", "episode_number", "arrive"])
enc = read("step1_encounters", ["genc_id", "discharge_disposition", "dv_to_acute_care_institution_derived",
                                "transfer_institution_to_type_mns", "transfer_institution_to_mns",
                                "hospital_institution_id"])
for c in ["transfer_institution_to_type_mns", "transfer_institution_to_mns", "hospital_institution_id",
          "dv_to_acute_care_institution_derived"]:
    if c not in enc.columns: enc[c] = np.nan
e = link.merge(enc, on="genc_id", how="left")
e["to_acute"] = np.isin(num(e.discharge_disposition), TRANSFER_DISP) | \
                e.dv_to_acute_care_institution_derived.astype("boolean").fillna(False).astype(bool)
last = e[e.episode_number == 1].sort_values(["pid", "arrive"]).groupby("pid").tail(1).set_index("pid")

gemini_ids = set(enc.hospital_institution_id.dropna().astype(str).str.strip())       # GEMINI hospitals' own numbers
to_id = last.transfer_institution_to_mns.astype(str).str.strip()
t["sent_out"] = t.pid.map(last.to_acute).fillna(False).astype(bool) & (t.died == 0)
t["dest"] = t.pid.map(last.transfer_institution_to_type_mns.astype(str).str.strip().map(TYPES)).fillna("not recorded")
t["to_gemini"] = t.pid.map(to_id.isin(gemini_ids) & last.transfer_institution_to_mns.notna()).fillna(False).astype(bool)
t["lost_acute"] = t.sent_out & t.dest.isin(["acute hospital", "not recorded"])         # truly unobserved acute care
print(f"GEMINI hospital numbers found: {len(gemini_ids)}  (only a count, no numbers shown)")

PH = [p for p in ORDER if p in set(t.phenotype)]
rows = []
for nm, g in [("all clustered", t)] + [(SHORT[p], t[t.phenotype == p]) for p in PH]:
    s = g[g.sent_out]
    rows.append({"group": nm, "patients": hide(len(g)),
                 "sent out (old definition)": npct(g.sent_out),
                 "  -> rehab": npct(s.dest == "rehab"),
                 "  -> complex continuing care": npct(s.dest == "complex continuing care"),
                 "  -> other / not recorded": npct(s.dest.isin(["other", "not recorded"])),
                 "  -> ACUTE hospital": npct(s.dest == "acute hospital"),
                 "       of these, a GEMINI hospital": npct(s.loc[s.dest == "acute hospital", "to_gemini"])
                 if (s.dest == "acute hospital").any() else "-",
                 "TRULY LOST (acute or not recorded), % of all patients": npct(g.lost_acute)})
prof = pd.DataFrame(rows)
print("\n1. Destination of patients sent out of GEMINI (% of sent-out, last row % of all patients)")
print(prof.set_index("group").T.to_string())
save(prof, "H3_destinations")

# 2. ORs when only the truly-lost (acute) patients are treated as unknown
out_rows = []
for label, y in [("in-hospital death", "died"), ("ICU", "icu"), ("SDH surgery (code)", "surgery"),
                 ("discharged home", "home")]:
    base = t[y].astype(float)
    for sc, vals in [("main", base),
                     ("truly-lost excluded", base.where(~t.lost_acute)),
                     ("truly-lost all had it", base.where(~t.lost_acute, 1.0))]:
        d = t.assign(yy=num(vals))
        res = or_table(d, "phenotype", "yy", COV)
        row = {"outcome": label, "scenario": sc, "patients": hide(d.yy.notna().sum())}
        for p in PH[1:]:
            row[f"OR {SHORT[p]}"] = res.get(p, "-")
        out_rows.append(row)
ors = pd.DataFrame(out_rows)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 20)
print(f"\n2. Adjusted ORs vs {REF}, only acute transfers treated as unknown")
print(ors.to_string(index=False))
save(ors, "H3_or")

# 3. does step 4 call rehab patients "sent to an acute hospital"? (affects the readmission denominator)
if "discharged_to_acute_hospital" in t.columns:
    s = t[t.sent_out]
    print("\n3. Step 4 flag discharged_to_acute_hospital = yes, by real destination:")
    for dname in ["acute hospital", "rehab", "complex continuing care", "other", "not recorded"]:
        g = s[s.dest == dname]
        if len(g): print(f"   {dname:<26} {npct(g.discharged_to_acute_hospital.astype('boolean').fillna(False))}")
