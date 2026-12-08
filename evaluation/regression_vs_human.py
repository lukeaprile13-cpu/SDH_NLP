"""
Did a rule change make the NLP worse on real reports? Run on GEMINI.

    python evaluation/regression_vs_human.py HUMAN_SHEET.csv RESULTS_BEFORE.csv RESULTS_AFTER.csv [out.csv]

HUMAN_SHEET: the extraction app file (e.g. sdh_dev_extraction_Student_1.csv);
RESULTS_BEFORE / AFTER: the NLP output on the same reports from the old and the
new notebook (the batch notebook's OUTPUT_CSV). Rows are matched on the first
two columns. For every value that changed between BEFORE and AFTER it says
whether the change agrees with the human ("newly right"), disagrees ("newly
wrong") or neither. Newly wrong values are the ones to look at. No report text
is written.
"""
import re
import sys
import pandas as pd

human, before, after = (pd.read_csv(p, dtype=str, keep_default_na=False) for p in sys.argv[1:4])
out_path = sys.argv[4] if len(sys.argv) > 4 else "nlp_regression_vs_human.csv"
SKIP = {"report", "report_whole", "tree", "error", "review_flag"}

def tidy(v):
    v = re.sub(r"\s+", " ", str(v).strip().lower())
    v = {"": "nr", "na": "nr", "nan": "nr", "none": "nr", "yes": "yes ns", "falx": "nr"}.get(v, v)
    try:
        return f"{float(v):g}"
    except ValueError:
        return v

def keyed(t):
    t = t.copy()
    t.index = t.iloc[:, 0].str.strip() + "|" + t.iloc[:, 1].str.strip()
    t.columns = [re.sub(r"[\\s_]+", "_", str(c).strip().lower()) for c in t.columns]
    return t

human, before, after = keyed(human), keyed(before), keyed(after)
reports = human.index.intersection(before.index).intersection(after.index)
columns = [c for c in after.columns if c in before.columns and c in human.columns and c not in SKIP][2:]

rows = []
for c in columns:
    for k in reports:
        b, a, h = tidy(before.at[k, c]), tidy(after.at[k, c]), tidy(human.at[k, c])
        if a == b:
            continue
        verdict = "newly right" if a == h else ("newly wrong" if b == h else "changed, still wrong")
        rows.append({"report": k, "variable": c, "human": human.at[k, c], "before": before.at[k, c],
                     "after": after.at[k, c], "verdict": verdict})

out = pd.DataFrame(rows, columns=["report", "variable", "human", "before", "after", "verdict"])
out.sort_values(["verdict", "variable"]).to_csv(out_path, index=False)
print(f"{len(reports)} reports, {len(columns)} variables compared; {len(out)} values changed -> {out_path}")
if len(out):
    print(out["verdict"].value_counts().to_string())
    print("\nnewly wrong by variable:")
    print(out[out.verdict == "newly wrong"]["variable"].value_counts().to_string() or "  none")
