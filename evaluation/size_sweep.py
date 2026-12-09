"""
Size sweep: every way of writing an SDH thickness, a midline shift and a falx
thickness, with several values, as constructed sentences (no report text).
Checks the number lands in the right column and nowhere else.

    python evaluation/size_sweep.py [NLP_v5.ipynb] [--show N]
"""
import contextlib
import io
import os
import sys
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from compare_to_human import load_notebook  # noqa: E402

# (thickness in mm, long axis in mm)
VALUES = [(8, 26), (12, 41), (3.5, 18), (25, 60)]

def mm(v):
    return f"{v:g} mm"

def cm(v):
    return f"{v / 10:g} cm"

# {t} = thickness, {L} = long axis, written in mm or in cm
IN_SENTENCE = [
    "Left subdural hematoma measuring {t}.", "Left subdural hematoma measuring up to {t}.", "Left subdural hematoma measuring approximately {t}.",
    "Left subdural hematoma measuring at least {t}.", "Left subdural hematoma measuring {t} in thickness.", "Left subdural hematoma measuring {t} in maximal thickness.",
    "Left subdural hematoma measuring {t} in greatest depth.", "Left subdural hematoma measuring {t} in width.", "Left subdural hematoma measuring {t} in transverse dimension.",
    "Left subdural hematoma with a maximal thickness of {t}.", "Left subdural hematoma with a thickness of {t}.", "Left subdural hematoma with maximum depth of {t}.",
    "Left subdural hematoma, {t} thick.", "Left subdural hematoma up to {t} thick.", "Left subdural hematoma ({t}).", "Left subdural hematoma which measures {t}.",
    "Left subdural hematoma that measures up to {t}.", "{T} left subdural hematoma.", "Left subdural hematoma measuring {t} in maximum thickness.",
    # two dimensions
    "Left subdural hematoma measuring {L} x {t}.", "Left subdural hematoma measuring {L} by {t}.",
    "Left subdural hematoma measuring {L} AP by {t} transverse.", "Left subdural hematoma measuring {t} transverse by {L} AP.",
    "Left subdural hematoma measuring {L} craniocaudal by {t} transverse.", "Left subdural hematoma measuring {L} in length and {t} in thickness.",
    "Left subdural hematoma measuring {t} in thickness and {L} in length.",
    # an earlier size is not the size
    "Left subdural hematoma measuring {t} (previously {p}).", "Left subdural hematoma measuring {t}, previously {p}.",
    "Left subdural hematoma has increased from {p} to {t}.", "Left subdural hematoma now measuring {t} compared to {p} previously.",
]
SEPARATE = [
    "It measures {t}.", "It measures up to {t} in thickness.", "This measures up to {t} in thickness.", "Maximum thickness is {t}.",
    "The maximal thickness is {t}.", "It has a maximal thickness of {t}.", "The collection measures {t} in greatest depth.",
    "Maximum dimensions are {L} AP by {t} transverse.", "Maximal dimensions are {L} x {t}.", "It measures {L} x {t}.", "It is {t} thick.",
    "Maximal width is {t}.", "It measures {t} in maximal thickness, previously {p}.",
]
SHIFT = ["There is {s} of midline shift to the right.", "There is midline shift of {s} to the right.", "There is {s} rightward midline shift.",
         "Rightward midline shift measuring {s}.", "There is midline shift up to {s} to the right.", "There is midline shift by at least {s} to the right.",
         "There is rightward midline shift of {s}.", "Midline shift measures {s} to the right.", "There is {s} of rightward shift of the midline."]
FALX = ["Subdural hematoma along the falx measuring {t}.", "Parafalcine subdural hematoma measuring up to {t}.",
        "Subdural hematoma along the falx with a maximal thickness of {t}.", "Thin subdural hematoma along the falx, {t} thick."]


def cases():
    for t, L in VALUES:
        p = round(t * 0.6, 1)
        for unit in (mm, cm):
            fill = dict(t=unit(t), L=unit(L), p=unit(p), T=unit(t)[0].upper() + unit(t)[1:])
            for frame in IN_SENTENCE:
                yield "in sentence", frame, frame.format(**fill), {"L_thickness_mm": float(t)}, ("midline_shift_mm", "R_thickness_mm")
            for frame in SEPARATE:
                yield "own sentence", frame, "Left subdural hematoma. " + frame.format(**fill), {"L_thickness_mm": float(t)}, ("midline_shift_mm", "R_thickness_mm")
            s = unit(5 if t != 5 else 6)
            for frame in SHIFT:
                yield "midline shift", frame, "Left subdural hematoma measuring 10 mm. " + frame.format(s=s), \
                    {"midline_shift_mm": float(5), "L_thickness_mm": 10.0, "midline_shift_direction": "Right"}, ()
            for frame in FALX:
                yield "falx", frame, frame.format(t=unit(t)), {"parafalcine_thickness_mm": float(t)}, ("L_thickness_mm", "R_thickness_mm", "midline_shift_mm")


def main():
    nb = next((a for a in sys.argv[1:] if a.endswith(".ipynb")), os.path.join(HERE, "..", "NLP_v5.ipynb"))
    show = int(sys.argv[sys.argv.index("--show") + 1]) if "--show" in sys.argv else 40
    with contextlib.redirect_stdout(io.StringIO()):
        g = load_notebook(nb)
    total, fails = Counter(), defaultdict(list)
    for kind, frame, text, want, empty in cases():
        with contextlib.redirect_stdout(io.StringIO()):
            row = g["final_output"](g["run_report"](text))
        def val(k):
            v = row.get(k, "NR")
            try:
                return float(v)
            except (TypeError, ValueError):
                return str(v)
        wrong = {k: val(k) for k, v in want.items() if (abs(val(k) - v) > 0.05 if isinstance(v, float) and isinstance(val(k), float) else val(k) != v)}
        leak = {k: row.get(k) for k in empty if str(row.get(k, "NR")) not in ("NR", "")}
        total[kind] += 1
        if wrong or leak:
            fails[kind].append((frame, text, want, wrong, leak))
    n = sum(total.values()); f = sum(len(v) for v in fails.values())
    print(f"size sweep: {n - f}/{n} pass")
    for kind in total:
        print(f"  {kind}: {total[kind] - len(fails[kind])}/{total[kind]}")
        for fr, c in Counter(x[0] for x in fails[kind]).most_common(40):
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
