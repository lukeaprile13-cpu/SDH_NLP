"""
Mass effect / effacement sweep: every combination of wording x structure x
grade (and "no ..."), as constructed sentences after "Left subdural
hematoma." (no report text). Checks the column, its grade and side, and that
one effect does not fill another column.

    python evaluation/mass_effect_sweep.py [NLP_v5.ipynb] [--show N]
"""
import contextlib
import io
import os
import sys
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from compare_to_human import load_notebook  # noqa: E402

# grade word as adjective / adverb -> expected value
GRADES = [("", "", "Yes NS"), ("mild ", "mildly ", "Mild"), ("minimal ", "minimally ", "Mild"), ("slight ", "slightly ", "Mild"),
          ("partial ", "partially ", "Mild"), ("moderate ", "moderately ", "Moderate"), ("marked ", "markedly ", "Severe"),
          ("severe ", "severely ", "Severe"), ("significant ", "significantly ", "Severe"), ("complete ", "completely ", "Severe")]

# structure -> (column, side column, expected side); the SDH is on the left, so a right structure tests the side
STRUCTURES = [
    ("right lateral ventricle", "effacement_lateral_ventricle", "l_ventricle_laterality", "Right"),
    ("left lateral ventricle", "effacement_lateral_ventricle", "l_ventricle_laterality", "Left"),
    ("lateral ventricles", "effacement_lateral_ventricle", "l_ventricle_laterality", "Bilateral"),
    ("frontal horn of the right lateral ventricle", "effacement_lateral_ventricle", "l_ventricle_laterality", "Right"),
    ("right frontal horn", "effacement_lateral_ventricle", "l_ventricle_laterality", "Right"),
    ("atrium of the right lateral ventricle", "effacement_lateral_ventricle", "l_ventricle_laterality", "Right"),
    ("third ventricle", "effacement_third_ventricle", None, None),
    ("ventricular system", "effacement_ventricular_system", None, None),
    ("ventricles", "effacement_ventricular_system", None, None),
    ("right frontal sulci", "effacement_sulci", "effacement_sulci_laterality", "Right"),
    ("right cerebral sulci", "effacement_sulci", "effacement_sulci_laterality", "Right"),
    ("sulci", "effacement_sulci", "effacement_sulci_laterality", "NR"),
    ("cortical sulci", "effacement_sulci", "effacement_sulci_laterality", "NR"),
    ("adjacent sulci", "effacement_sulci", "effacement_sulci_laterality", "Left"),
]

def plural(s):
    return s.endswith(("sulci", "ventricles", "horns")) or s in ("sulci",)

def effacement_frames(s):
    be = "are" if plural(s) else "is"
    Cap = s[0].upper() + s[1:]
    return [
        ("There is {a}effacement of the {s}.", "a"),
        ("Left SDH causing {a}effacement of the {s}.", "a"),
        ("There is {a}compression of the {s}.", "a"),
        ("There is {a}narrowing of the {s}.", "a"),
        ("The {s} " + be + " {d}effaced.", "d"),
        ("The {s} " + be + " {d}compressed.", "d"),
        ("It is {d}effacing the {s}.", "d"),
        ("It is {d}compressing the {s}.", "d"),
        ("Left SDH {d}effacing the {s}.", "d"),
        ("This results in {a}effacement of the {s}.", "a"),
        ("There is {a}mass effect on the {s}.", "a"),
    ]

NEG_EFF = ["There is no effacement of the {s}.", "No compression of the {s}.", "Without effacement of the {s}.",
           "The {s} are not effaced.", "No significant effacement of the {s}."]

MASS_FRAMES = [("There is {a}mass effect.", "a"), ("Left SDH with {a}mass effect.", "a"), ("Left SDH causing {a}mass effect.", "a"),
               ("There is {a}local mass effect.", "a"), ("There is {a}regional mass effect.", "a"),
               ("There is {a}mass effect on the left cerebral hemisphere.", "a"), ("There is {a}pressure effect.", "a"),
               ("There is {a}compressive effect on the adjacent brain.", "a"), ("Mass effect is {d}present.", None),
               ("It is {d}compressing the brain surface.", "d"), ("It is {d}compressing the adjacent brain parenchyma.", "d"),
               ("Left SDH {d}compressing the left cerebral hemisphere.", "d")]
NEG_MASS = ["No mass effect.", "No significant mass effect.", "Without mass effect.", "No appreciable mass effect.",
            "There is no mass effect.", "No mass effect or midline shift.", "Not compressing the brain."]

ALL_EFFECT_COLS = ["mass_effect_present", "effacement_sulci", "effacement_lateral_ventricle", "effacement_third_ventricle",
                   "effacement_ventricular_system", "midline_shift_present"]


def cases():
    for s, col, side_col, side in STRUCTURES:
        for frame, kind in effacement_frames(s):
            for adj, adv, grade in GRADES:
                if "mass effect on" in frame and adj in ("partial ", "complete "):
                    continue
                text = frame.replace("{s}", s).replace("{a}", adj).replace("{d}", adv)
                want = {col: grade}
                if side_col:
                    want[side_col] = side
                also = {"mass_effect_present": grade} if "mass effect on" in frame else {}
                want.update(also)
                yield "effacement", frame, text, want
        for frame in NEG_EFF:
            if "are not" in frame and not plural(s):
                frame = frame.replace("are not", "is not")
            yield "effacement no", frame, frame.replace("{s}", s), {col: "No"}
    for frame, kind in MASS_FRAMES:
        for adj, adv, grade in GRADES:
            if adj in ("partial ", "complete "):
                continue
            if kind is None and adv:
                continue
            text = frame.replace("{a}", adj).replace("{d}", adv)
            yield "mass effect", frame, text, {"mass_effect_present": grade}
    for frame in NEG_MASS:
        want = {"mass_effect_present": "No"}
        if "midline" in frame:
            want["midline_shift_present"] = "No"
        yield "mass effect no", frame, frame, want


def main():
    nb = next((a for a in sys.argv[1:] if a.endswith(".ipynb")), os.path.join(HERE, "..", "NLP_v5.ipynb"))
    show = int(sys.argv[sys.argv.index("--show") + 1]) if "--show" in sys.argv else 40
    with contextlib.redirect_stdout(io.StringIO()):
        g = load_notebook(nb)
    total, fails = Counter(), defaultdict(list)
    for kind, frame, text, want in cases():
        with contextlib.redirect_stdout(io.StringIO()):
            row = g["final_output"](g["run_report"]("Left subdural hematoma. " + text))
        wrong = {k: str(row.get(k, "NR")) for k, v in want.items() if str(row.get(k, "NR")) != v}
        # one effect must not fill another (except mass effect named "on" a structure)
        leak = {k: row.get(k) for k in ALL_EFFECT_COLS if k not in want and str(row.get(k, "NR")) not in ("NR", "")}
        if row.get("laterality") != "Left":
            leak["laterality"] = row.get("laterality")
        total[kind] += 1
        if wrong or leak:
            fails[kind].append((frame, text, want, wrong, leak))
    n = sum(total.values()); f = sum(len(v) for v in fails.values())
    print(f"mass effect sweep: {n - f}/{n} pass")
    for kind in total:
        print(f"  {kind}: {total[kind] - len(fails[kind])}/{total[kind]}")
        for fr, c in Counter(x[0] for x in fails[kind]).most_common(12):
            print(f"      {c:4} fail  {fr}")
    shown = 0
    for kind in fails:
        for frame, text, want, wrong, leak in fails[kind]:
            if shown >= show:
                break
            print(f"    [{kind}] {text}\n        want {want}  got {wrong}  {('LEAK ' + str(leak)) if leak else ''}")
            shown += 1
    return 0 if f == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
