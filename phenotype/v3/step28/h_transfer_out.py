# =====================================================================
# STEP 28 H - PATIENTS SENT TO A HOSPITAL OUTSIDE GEMINI   (run on GEMINI, after steps 3, 4 and 14c)
# Problem: if the LAST stay of a patient's first episode ends "discharged to an acute care hospital" and no
# GEMINI stay follows, what happened next (surgery, ICU, death, discharge home) is invisible. Those events are
# counted as "no" in the main analysis. Not a problem for the phenotypes (baseline data come before the transfer).
#
#   1. HOW MANY, and by phenotype (and what we know about them before they left)
#   2. ROUND TRIPS: patients who went out and came back (joined by the 30-day rule), by phenotype
#   3. ORs (age + sex + hospital + year, vs older large) for death / ICU / surgery / home under 6 scenarios:
#        main            as coded (unknown = no event)
#        excluded        transferred-out patients removed
#        all had it      every transferred-out patient had the event   (home: every one eventually went home)
#        against         extreme: event in the reference group's transferred-out patients only
#        for             the reverse extreme: event in the other groups' transferred-out patients only
#      Unknown events are only ever ADDED (what was seen before the transfer is kept); main = "none had it".
#      If an OR keeps its direction and stays clear of 1 in every row, the gap cannot explain the finding.
#   4. surgery with "code OR post-op CT" (catches some outside surgery) for comparison
# Readmission already leaves these patients out (step 4d), so it is not re-run.
# Output: step28_H_counts.csv, step28_H_or_scenarios.csv  (counts only, <6 hidden)
# =====================================================================
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else ".")
from common import *
import warnings
warnings.filterwarnings("ignore")

TRANSFER_DISP = [1, 10, 20]
COV = "age + female + C(hospital) + C(year)"

header("STEP 28 H - patients sent to a hospital outside GEMINI")
t = outcome_table()

# 0. who was sent out at the END of the first episode (last stay of episode 1 -> acute hospital, not died)
link = read("step3_encounter_episodes", ["pid", "genc_id", "episode_number", "order_in_episode", "arrive",
                                         "joined_round_trip_only"])
enc = read("step1_encounters", ["genc_id", "discharge_disposition", "dv_to_acute_care_institution_derived",
                                "dv_icu_entry_derived"])
e = link.merge(enc, on="genc_id", how="left")
for c in ["discharge_disposition", "dv_to_acute_care_institution_derived", "joined_round_trip_only"]:
    if c not in e.columns:
        print(f"  note: {c} not found - treated as blank"); e[c] = np.nan
e["to_acute"] = np.isin(num(e.discharge_disposition), TRANSFER_DISP) | \
                e.dv_to_acute_care_institution_derived.astype("boolean").fillna(False).astype(bool)
ep1 = e[e.episode_number == 1].sort_values(["pid", "arrive"])
last = ep1.groupby("pid").tail(1).set_index("pid")
t["sent_out"] = t.pid.map(last.to_acute).fillna(False).astype(bool) & (t.died == 0)
rt = ep1.groupby("pid").joined_round_trip_only.apply(lambda s: s.astype("boolean").fillna(False).astype(bool).any())
t["round_trip"] = t.pid.map(rt).fillna(False).astype(bool)
if "probable_outside_surgery" in t.columns:
    t["outside_surg"] = t.probable_outside_surgery.astype("boolean").fillna(False).astype(bool)
else:
    t["outside_surg"] = False
t["surgery_code_or_ct"] = t.surgery
s4f = read("step4f_ct_surgery_flags", ["pid", "sdh_surgery_code_or_ct"])
if "sdh_surgery_code_or_ct" in s4f.columns:
    t = t.drop(columns="surgery_code_or_ct").merge(s4f, on="pid", how="left")
    t["surgery_code_or_ct"] = np.nan_to_num(num(t.sdh_surgery_code_or_ct.astype("boolean")))
PH = [p for p in ORDER if p in set(t.phenotype)]

# 1 + 2. counts by phenotype
rows = []
for nm, g in [("all clustered", t)] + [(SHORT[p], t[t.phenotype == p]) for p in PH]:
    so = g[g.sent_out]
    rows.append({"group": nm, "patients": hide(len(g)),
                 "sent out, never back in GEMINI": npct(g.sent_out),
                 "  of these: surgery code before leaving": npct(so.surgery == 1) if len(so) else "-",
                 "  of these: ICU before leaving": npct(so.icu == 1) if len(so) else "-",
                 "round trip (out and back, 30-day rule)": npct(g.round_trip),
                 "  of these: post-op CT on return, no code (outside surgery)": npct(g.loc[g.round_trip, "outside_surg"])
                 if g.round_trip.any() else "-"})
cnt = pd.DataFrame(rows)
print("\n1-2. Transferred out of GEMINI, by phenotype")
print(cnt.set_index("group").T.to_string())
save(cnt, "H_counts")

# 3. OR scenarios
def scenarios(y):
    """unknown events can only be ADDED: what we saw before the transfer (e.g. ICU, surgery code) is kept"""
    base = t[y].astype(float)
    so, ref = t.sent_out, t.phenotype.eq(REF)
    add = lambda mask: base.where(~(so & mask), 1.0)          # event = yes for transferred-out patients in mask
    return {
        "main (as coded; unknown = no)": base,
        "transferred-out excluded": base.where(~so),
        "all transferred-out had it": add(pd.Series(True, index=t.index)),
        "against the finding (reference group only)": add(ref),
        "for the finding (other groups only)": add(~ref),
    }

out_rows = []
OUTCOMES = [("in-hospital death", "died"), ("ICU", "icu"), ("SDH surgery (code)", "surgery"),
            ("SDH surgery (code or CT)", "surgery_code_or_ct"), ("discharged home", "home")]
for label, y in OUTCOMES:
    if y not in t.columns or t[y].notna().sum() == 0:
        continue
    for sc, vals in scenarios(y).items():
        d = t.assign(yy=num(vals))
        res = or_table(d, "phenotype", "yy", COV, label=f"H {label} | {sc}")
        row = {"outcome": label, "scenario": sc,
               "events / patients": f"{hide(np.nansum(d.yy))} / {hide(d.yy.notna().sum())}"}
        for p in PH[1:]:
            row[f"OR {SHORT[p]}"] = res.get(p, "-")
        out_rows.append(row)
    print(f"  done: {label}", flush=True)
ors = pd.DataFrame(out_rows)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 20)
print(f"\n3. Adjusted ORs vs {REF} ({COV}) under each scenario")
for label, _ in OUTCOMES:
    sub = ors[ors.outcome == label]
    if len(sub):
        print(f"\n--- {label} ---"); print(sub.drop(columns="outcome").to_string(index=False))
save(ors, "H_or_scenarios")
save_master("H")
print("\nHow to read it: the 'against' and 'for' rows are the extremes. If each OR stays on the same side of 1 in"
      "\nevery row, patients lost to a non-GEMINI hospital cannot explain the phenotype differences.")
