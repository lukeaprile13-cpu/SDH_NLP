# =====================================================================
# STEP 28 E - COMPETING RISKS (plan analysis 7)
#   python e_competing.py
# Time zero = presentation; time = days in the first episode (to death or final discharge).
# 1. Discharge HOME. States: home (event) | died in hospital (competing) | discharged elsewhere: rehab, long-term care,
#    another acute hospital, other (competing: a patient sent elsewhere is no longer "at risk" of going home from here).
# 2. Death in hospital with discharge alive as the competing event (as step 25, for the master table).
# 3. SDH SURGERY, when procedure dates exist in GEMINI: surgery (event) | death before surgery (competing) |
#    discharge or transfer out before surgery (competing). Without dates: a landmark analysis instead (patients alive
#    and still in hospital at 48 h), which removes the earliest deaths that had no chance of surgery.
# 4. 90-day readmission: death after discharge is only recorded if it happens in a GEMINI hospital, so a competing-risk
#    analysis is NOT possible; readmission stays restricted to survivors with full follow-up (stated as a limitation).
# Aalen-Johansen cumulative incidence by phenotype; cause-specific Cox hazard ratios (age + sex) vs older large SDH.
# A persisting difference is described as a difference in care pathway, not as a treatment decision: selection,
# treatment limits, frailty and anatomy are not measured.
# =====================================================================
import re
import numpy as np, pandas as pd
import pyarrow.parquet as pq
from common import *

x = load_inputs()
t = outcome_table()
t = t[t.pid.isin(set(x.pid))].copy()
t = t[t.los.notna() & (t.los >= 0)].reset_index(drop=True)
print(f"Patients with a known length of stay: {len(t):,}")


def aalen_johansen(time, event, causes, at):
    """cumulative incidence of each cause at the times in `at` (event 0 = censored)"""
    d = pd.DataFrame({"t": time, "e": event}).sort_values("t")
    times = np.sort(d.t.unique()); n = len(d); s = 1.0; cif = {c: 0.0 for c in causes}
    out = {c: {} for c in causes}; i = 0; at = sorted(at); j = 0
    grouped = d.groupby("t").e
    counts = {tt: g.value_counts().to_dict() for tt, g in grouped}
    at_risk = n
    for tt in times:
        while j < len(at) and at[j] < tt:
            for c in causes: out[c][at[j]] = cif[c]
            j += 1
        cnt = counts[tt]; d_all = sum(v for k_, v in cnt.items() if k_ != 0)
        for c in causes: cif[c] += s * cnt.get(c, 0) / at_risk
        s *= 1 - d_all / at_risk
        at_risk -= sum(cnt.values())
    while j < len(at):
        for c in causes: out[c][at[j]] = cif[c]
        j += 1
    return out

def cs_cox(d, cause, label):
    from statsmodels.duration.hazard_regression import PHReg
    d = d.copy(); d["status"] = (d.event == cause).astype(float)
    d["phen"] = np.asarray(d.phenotype, dtype=object)
    res = {}
    try:
        m = PHReg.from_formula(f"time ~ C(phen, Treatment('{REF}')) + age + female", d[["time", "status", "phen", "age",
                               "female"]].dropna(), status="status", ties="efron").fit()
        ci = m.conf_int(); names = m.model.exog_names
        for i, nm in enumerate(names):
            if nm.startswith("C(phen"):
                lab_ = nm.split("[T.")[-1].rstrip("]")
                est, lo, hi = np.exp(m.params[i]), np.exp(ci[i][0]), np.exp(ci[i][1])
                res[lab_] = f"{est:.2f} ({lo:.2f}-{hi:.2f})"
                record("7 competing risks", label, "clustered cohort", len(d), REF, "age + female",
                       "cause-specific Cox", lab_, est, lo, hi, m.pvalues[i], "HR")
    except Exception as e:
        print(f"  Cox failed: {type(e).__name__}: {str(e)[:150]}")
    return res

def report(d, causes, names, at, title, tag):
    header(title)
    rows = []
    for p in ORDER:
        g = d[d.phenotype == p]
        ci = aalen_johansen(g.time.values, g.event.values, list(causes), at)
        r = {"phenotype": SHORT[p], "patients": hide(len(g))}
        for c in causes:
            nev = int((g.event == c).sum())
            for a in at:
                r[f"{names[c]} by day {a:g}"] = "<6 events" if 0 < nev < 6 else f"{100 * ci[c][a]:.1f}%"
        rows.append(r)
    tab = pd.DataFrame(rows)
    print("Cumulative incidence (Aalen-Johansen):")
    print(tab.T.to_string(header=False))
    hr = {c: cs_cox(d, c, f"{tag}: {names[c]}") for c in causes}
    print("\nCause-specific hazard ratios vs older large SDH (age + sex):")
    hrt = pd.DataFrame({"phenotype": [SHORT[p] for p in ORDER[1:]],
                        **{names[c]: [hr[c].get(p, "-") for p in ORDER[1:]] for c in causes}})
    print(hrt.to_string(index=False))
    save(tab, f"7_{tag}_cif"); save(hrt, f"7_{tag}_hr")


# 1. discharge home ---------------------------------------------------------------------------------------
dest = t.discharge_destination.astype(str).str.lower()
d = t.assign(time=t.los,
             event=np.select([t.died == 1, dest.str.contains("home")], [2, 1], 3))
report(d, [1, 2, 3], {1: "home", 2: "died", 3: "discharged elsewhere"}, [7, 14, 30, 60],
       "7.1 Discharge home, with death and discharge elsewhere as competing events", "home")

# 2. death ------------------------------------------------------------------------------------------------
d = t.assign(time=t.los, event=np.where(t.died == 1, 1, 2))
report(d, [1, 2], {1: "died", 2: "discharged alive"}, [7, 14, 30],
       "7.2 In-hospital death, with discharge alive as the competing event", "death")

# 3. surgery ----------------------------------------------------------------------------------------------
SDH_SURG = ("1AA52SE", "1AA52SZ", "1AA52HA", "1EA72", "1EA87", "1AA87")      # step 4c sdh_surgery_only
link = read("step3_encounter_episodes", ["pid", "genc_id", "episode_number"])
link = link[(link.episode_number == 1) & link.pid.isin(set(t.pid))]
ours = set(link.genc_id); first_surg = None
for name in ["ipintervention", "erintervention"]:
    fp = find(name)
    if fp is None: continue
    cols = pq.ParquetFile(fp).schema_arrow.names
    dcol = next((c for c in cols if re.search(r"(start|intervention|episode).*date", c, re.I)), None) or \
           next((c for c in cols if re.search(r"date", c, re.I)), None)
    tcol = next((c for c in cols if re.search(r"(start|intervention|episode).*time$", c, re.I) and c != dcol), None)
    if dcol is None: continue
    print(f"\n{name}: procedure date column '{dcol}'" + (f", time column '{tcol}'" if tcol else " (date only)"))
    parts = []
    for bt in pq.ParquetFile(fp).iter_batches(batch_size=200_000, columns=["genc_id", "intervention_code", dcol] + ([tcol] if tcol else [])):
        bt = bt.to_pandas(); bt["genc_id"] = bt.genc_id.astype(str); bt = bt[bt.genc_id.isin(ours)]
        code = bt.intervention_code.astype(str).str.upper().str.replace(r"[^A-Z0-9]", "", regex=True)
        bt = bt[code.str.startswith(SDH_SURG)]
        if bt.empty: continue
        when = pd.to_datetime(bt[dcol], errors="coerce")
        if tcol:
            when = when + pd.to_timedelta(bt[tcol].astype(str).str.extract(r"(\d{1,2}):?(\d{2})")
                                          .astype(float).pipe(lambda m: m[0] * 60 + m[1]).fillna(0), unit="m")
        parts.append(pd.DataFrame({"genc_id": bt.genc_id.values, "when": when.values}))
    if parts:
        s = pd.concat(parts).merge(link[["genc_id", "pid"]], on="genc_id")
        fs = s.groupby("pid").when.min()
        first_surg = fs if first_surg is None else pd.concat([first_surg, fs]).groupby(level=0).min()

if first_surg is not None and first_surg.notna().any():
    t0 = pd.to_datetime(t.baseline_time_zero, errors="coerce")
    st = (pd.to_datetime(t.pid.map(first_surg)) - t0).dt.total_seconds() / 86400
    st = st.clip(lower=0)                                            # date-only codes: same day = day 0
    has = (t.surgery == 1) & st.notna() & (st <= t.los + 1)
    print(f"Patients with an SDH surgery code: {hide((t.surgery == 1).sum())}; with a usable date: {hide(has.sum())}")
    d = t.assign(time=np.where(has, st, t.los),
                 event=np.select([has, t.died == 1], [1, 2], 3))
    d = d[~((t.surgery == 1) & ~has)]                                # surgery code without a usable date: left out
    report(d, [1, 2, 3], {1: "SDH surgery", 2: "died before surgery", 3: "discharged / transferred, no surgery"},
           [1, 3, 7, 30], "7.3 SDH surgery, with death and discharge before surgery as competing events", "surgery")
else:
    print("\nNo procedure dates found: surgery timing cannot be modelled; landmark analysis below only.")

header("7.4 Landmark: SDH surgery among patients alive and in hospital at 48 h")
lm = t[t.los > 2].copy()                                         # still in hospital (alive) at 48 h
print(f"Patients at the 48 h landmark: {len(lm):,} (left out: died or discharged within 48 h: {hide(len(t) - len(lm))})")
o_all = or_table(t, "phenotype", "surgery", "age + female")
o_lm = or_table(lm, "phenotype", "surgery", "age + female", "7.4 surgery, 48 h landmark")
tab = pd.DataFrame({"phenotype": [SHORT[p] for p in ORDER[1:]], "surgery OR, all": [o_all.get(p, "-") for p in ORDER[1:]],
                    "surgery OR, alive in hospital at 48 h": [o_lm.get(p, "-") for p in ORDER[1:]]})
print(tab.to_string(index=False))
save(tab, "7_surgery_landmark")

header("7.5 90-day readmission")
print("Not analysed with competing risks: deaths after discharge are seen only if they happen in a GEMINI hospital.\n"
      "Readmission stays restricted to survivors not sent to another acute hospital, with full follow-up (limitation).")
save_master("e")
print("\nDone.")
