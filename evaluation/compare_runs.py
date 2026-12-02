"""
Compare two NLP result files of the same reports (before / after a change).

    python evaluation/compare_runs.py SDH_results_before.csv SDH_results_after.csv [out.csv]

Matches rows on the first two columns (the report numbers), compares every
column both files have (the report text, tree and error columns are skipped)
and writes one row per changed value: ids, column, before, after. Columns only
in one file are listed. No report text is written.
"""
import sys
import pandas as pd

SKIP = {"report", "report_whole", "tree", "error"}

before = pd.read_csv(sys.argv[1], dtype=str, keep_default_na=False)
after = pd.read_csv(sys.argv[2], dtype=str, keep_default_na=False)
out_path = sys.argv[3] if len(sys.argv) > 3 else "nlp_changes_before_after.csv"

ids = list(before.columns[:2])
key = lambda t: t[ids[0]].str.strip() + "|" + t[ids[1]].str.strip()
before.index, after.index = key(before), key(after)
common = before.index.intersection(after.index)

columns = [c for c in before.columns if c in after.columns and c not in SKIP and c not in ids]
rows = []
for c in columns:
    b, a = before.loc[common, c].str.strip(), after.loc[common, c].str.strip()
    for k in common[(b != a).values]:
        rows.append({ids[0]: k.split("|")[0], ids[1]: k.split("|")[1], "column": c, "before": b[k], "after": a[k]})

changes = pd.DataFrame(rows, columns=ids + ["column", "before", "after"])
changes.to_csv(out_path, index=False)

print(f"{len(common)} reports in both files | {len(columns)} columns compared | {len(changes)} values changed -> {out_path}")
only_b = [c for c in before.columns if c not in after.columns and c not in SKIP]
only_a = [c for c in after.columns if c not in before.columns and c not in SKIP]
if only_b: print("only in BEFORE:", ", ".join(only_b))
if only_a: print("only in AFTER: ", ", ".join(only_a))
if len(changes):
    print(changes["column"].value_counts().to_string())
