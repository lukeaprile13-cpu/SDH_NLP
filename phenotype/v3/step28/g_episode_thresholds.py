# =====================================================================
# STEP 28 G - EPISODE LINKING: DO THE HOUR / DAY THRESHOLDS MATTER?   (run on GEMINI, after step 1)
# Re-links encounters into episodes under different thresholds, using the same 3 rules as step 3a:
#   rule 1  gap <= ANY_H (12 h)                                     -> join, whatever the discharge record says
#   rule 2  gap <= TRANSFER_H (72 h) AND one transfer signal        -> join
#   rule 3  gap <= ROUND_TRIP_D (30 d) AND both records say acute -> acute (round trip outside GEMINI) -> join
# For each scenario it reports: episodes, patients transferred in their first episode, stays joined only by rule 3,
# patients whose first episode is different from the main rules, in-hospital death (first episode) and
# 30 / 90-day SDH readmission.
# The CLUSTERING is never affected: the baseline is always the patient's first encounter, under every scenario.
# Also describes the 12 h joins: overlaps, same hospital vs a different hospital, discharge record says home.
# Readmission here is a close copy of step 4d (survived, not sent to an acute hospital at the end of the first
# episode, full follow-up to 30 June 2024). It uses the LAST stay of the episode for "sent to acute", so the main
# row can differ slightly from step 4d; compare the rows with each other, not with step 4d.
# Output: step28_G_episode_thresholds.csv, step28_G_12h_joins.csv   (counts only, <6 hidden)
# =====================================================================
import os
import numpy as np, pandas as pd
from pathlib import Path

OUT = Path(os.environ.get("STEP28_OUT", "/mnt/nfs/home/sdh_endotypes/sdh_phenotype_outputv2"))
DATA_END = pd.Timestamp("2024-06-30")
TRANSFER_DISP = [1, 10, 20]

SCENARIOS = [                     # name, ANY_H, TRANSFER_H, ROUND_TRIP_D (0 = rule off)
    ("MAIN 12 h / 72 h / 30 d", 12, 72, 30),
    ("rule 1: 6 h", 6, 72, 30),
    ("rule 1: 24 h", 24, 72, 30),
    ("rule 2: 48 h", 12, 48, 30),
    ("rule 2: 96 h", 12, 96, 30),
    ("rule 3: 7 d", 12, 72, 7),
    ("rule 3: 14 d", 12, 72, 14),
    ("rule 3: 45 d", 12, 72, 45),
    ("rule 3: off", 12, 72, 0),
    ("all strict 6 h / 48 h / 7 d", 6, 48, 7),
    ("all loose 24 h / 96 h / 45 d", 24, 96, 45),
]

def hide(n):
    n = int(n)
    return "<6" if 0 < n < 6 else f"{n:,}"

def pct(k, n):
    k, n = int(k), int(n)
    if n == 0: return "-"
    return "<6" if 0 < k < 6 else f"{100 * k / n:.1f}%"

# 1. encounters (same preparation as step 3a)
cols = ["genc_id", "patient_id_hashed", "patient_id_missing", "time_zero", "discharge_ts", "hospital_num",
        "discharge_disposition", "dv_from_acute_care_institution_derived", "dv_to_acute_care_institution_derived",
        "dv_in_hospital_mortality_derived"]
enc = pd.read_parquet(OUT / "step1_encounters.parquet", columns=cols)
enc["genc_id"] = enc.genc_id.astype(str)
enc["pid"] = np.where(enc.patient_id_missing, "noid_" + enc.genc_id, enc.patient_id_hashed.astype(str))
enc["arrive"] = pd.to_datetime(enc.time_zero)
enc["leave"] = pd.to_datetime(enc.discharge_ts)
enc["transfer_flag"] = enc.dv_from_acute_care_institution_derived.fillna(False).astype(bool)
enc["to_acute_flag"] = enc.dv_to_acute_care_institution_derived.fillna(False).astype(bool)
enc["died"] = enc.dv_in_hospital_mortality_derived.fillna(False).astype(bool)
enc["sent_to_acute"] = enc.discharge_disposition.isin(TRANSFER_DISP) | enc.to_acute_flag
enc = enc.sort_values(["pid", "arrive"]).reset_index(drop=True)

same_patient = enc.pid.eq(enc.pid.shift())
prev_leave = enc.groupby("pid").leave.transform(lambda s: s.cummax().shift())
enc["gap_h"] = (enc.arrive - prev_leave).dt.total_seconds() / 3600
prev_code = enc.groupby("pid").discharge_disposition.shift().isin(TRANSFER_DISP)
prev_any = (prev_code | enc.groupby("pid").to_acute_flag.shift().fillna(False).astype(bool))
prev_hosp = enc.groupby("pid").hospital_num.shift()

def link(any_h, transfer_h, rt_days):
    r1 = enc.gap_h <= any_h
    r2 = (enc.gap_h <= transfer_h) & (enc.transfer_flag | prev_code)
    r3 = (enc.gap_h <= 24 * rt_days) & enc.transfer_flag & prev_any if rt_days else pd.Series(False, index=enc.index)
    joined = same_patient & (r1 | r2 | r3).fillna(False)
    only3 = joined & ~(r1 | r2).fillna(False)
    ep = (~joined).cumsum()
    epnum = ep.groupby(enc.pid).rank(method="dense").astype(int)
    return joined, only3, ep, epnum

def outcomes(ep, epnum):
    e = enc.assign(ep=ep, epnum=epnum)
    first = e[e.epnum == 1].sort_values("arrive")
    g = first.groupby("pid")
    o = pd.DataFrame({"n_stays": g.size(), "died": g.died.any(), "end": g.leave.max(),
                      "last_sent_acute": g.sent_to_acute.last(),
                      "stays": g.genc_id.apply(lambda s: "|".join(sorted(s)))})
    nxt = e[e.epnum == 2].groupby("pid").arrive.min()
    o["days_to_next"] = (nxt.reindex(o.index) - o.end).dt.total_seconds() / 86400
    res = {}
    for w in (30, 90):
        elig = ~o.died & ~o.last_sent_acute & (o.end <= DATA_END - pd.Timedelta(days=w))
        res[w] = (int((elig & (o.days_to_next <= w)).sum()), int(elig.sum()))
    return o, res

rows, base = [], None
for name, a, t, d in SCENARIOS:
    joined, only3, ep, epnum = link(a, t, d)
    o, rd = outcomes(ep, epnum)
    if base is None: base = o.stays
    changed = int((o.stays != base.reindex(o.index)).sum())
    rows.append({
        "scenario": name,
        "episodes": hide(ep.nunique()),
        "patients transferred in 1st episode": hide((o.n_stays > 1).sum()),
        "stays joined only by rule 3": hide(only3.sum()),
        "patients whose 1st episode differs from MAIN": hide(changed),
        "in-hospital death, 1st episode": pct(o.died.sum(), len(o)),
        "SDH readmission 30 d": f"{pct(*rd[30])} of {hide(rd[30][1])}",
        "SDH readmission 90 d": f"{pct(*rd[90])} of {hide(rd[90][1])}",
    })
    print(f"  done: {name}", flush=True)

res = pd.DataFrame(rows)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 20)
print(f"\n{len(enc):,} encounters, {enc.pid.nunique():,} patients\n")
print(res.to_string(index=False))
res.to_csv(OUT / "step28_G_episode_thresholds.csv", index=False)

# 2. what the 12 h joins are (main rules)
j12 = same_patient & (enc.gap_h <= 12)
k = enc[j12].assign(same_hosp=lambda x: x.hospital_num.eq(prev_hosp[j12]))
prev_disp = enc.groupby("pid").discharge_disposition.shift()[j12]
desc = pd.DataFrame({
    "12 h joins": [hide(len(k))],
    "overlap (arrived before the previous discharge)": [hide((k.gap_h < 0).sum())],
    "different hospital": [hide((~k.same_hosp).sum())],
    "same hospital": [hide(k.same_hosp.sum())],
    "same hospital, previous discharge NOT to acute care": [hide((k.same_hosp & ~prev_disp.isin(TRANSFER_DISP)).sum())],
    "previous discharge coded home (code 4/5)": [hide(prev_disp.isin([4, 5]).sum())],
    "with a transfer signal as well": [hide((k.transfer_flag | prev_code[j12]).sum())],
}).T.rename(columns={0: "count"})
print("\nWhat the 12 h joins are (main rules):")
print(desc.to_string())
desc.to_csv(OUT / "step28_G_12h_joins.csv")

print("\nHow to read it: if death and readmission barely move across rows, the thresholds don't drive the results."
      "\nThe clustering (baseline labs and CT) is identical in every row: it always uses the first encounter."
      "\nSaved: step28_G_episode_thresholds.csv, step28_G_12h_joins.csv")
