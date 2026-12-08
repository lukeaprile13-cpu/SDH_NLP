"""
Bleed sweep: every combination of a blood word, a linker and an anatomy, for
IVH, SAH, IPH and EDH, as constructed sentences after "Left subdural
hematoma." (no report text). Checks the bleed column (Yes / No for "no ...",
Yes for "possible ...") and that nothing leaks into the SDH columns.

    python evaluation/bleed_sweep.py [NLP_v5.ipynb] [--show N]
"""
import contextlib
import io
import itertools
import os
import sys
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from compare_to_human import load_notebook  # noqa: E402

BLOOD = ["blood", "hemorrhage", "hematoma", "clot", "bleed", "hemorrhagic products", "hyperdense blood", "acute blood", "a small amount of blood"]

IVH_ANATOMY = ["lateral ventricles", "right lateral ventricle", "left lateral ventricle", "third ventricle", "fourth ventricle",
               "ventricular system", "occipital horns of the lateral ventricles", "right occipital horn", "temporal horn of the left lateral ventricle",
               "frontal horns", "atrium of the right lateral ventricle", "trigone of the left lateral ventricle", "lateral and third ventricles",
               "dependent portions of the occipital horns", "ventricles"]
SAH_ANATOMY = ["sulci", "left frontal sulci", "right parietal sulci", "basal cisterns", "ambient cistern", "suprasellar cistern",
               "interpeduncular cistern", "right sylvian fissure", "sylvian fissures", "quadrigeminal cistern", "prepontine cistern",
               "subarachnoid space", "cerebral sulci", "perimesencephalic cisterns", "left convexity sulci"]
IPH_ANATOMY = ["left frontal lobe", "right temporal lobe", "basal ganglia", "left basal ganglia", "right thalamus", "pons",
               "right cerebellar hemisphere", "brain parenchyma", "left frontal white matter", "right corona radiata",
               "left internal capsule", "right parietal parenchyma", "left occipital lobe", "brainstem", "left cerebellum"]

FRAMES = {
    # (frame, which anatomy sets it applies to)
    "There is {b} in the {a}.": ("ivh", "sah", "iph"),
    "There is {b} within the {a}.": ("ivh", "sah", "iph"),
    "There is {b} seen in the {a}.": ("ivh", "sah", "iph"),
    "{B} is present in the {a}.": ("ivh", "sah", "iph"),
    "There is {b} layering in the {a}.": ("ivh",),
    "There is {b} extension into the {a}.": ("ivh",),
    "There is {b} extending into the {a}.": ("ivh",),
    "{B} extends into the {a}.": ("ivh",),
    "There is {b} tracking into the {a}.": ("ivh", "sah"),
    "There is {b} filling the {a}.": ("ivh", "sah"),
    "There is {b} layering dependently in the {a}.": ("ivh",),
    "Small amount of {b} in the {a}.": ("ivh", "sah", "iph"),
    "There is hyperdense material in the {a} concerning for {b}.": ("ivh", "sah", "iph"),
    "High density is seen within the {a}, suggestive of {b}.": ("ivh", "sah", "iph"),
}
COLUMN = {"ivh": "intraventricular_hemorrhage", "sah": "subarachnoid_hemorrhage", "iph": "parenchymal_hemorrhage"}
ANATOMY = {"ivh": IVH_ANATOMY, "sah": SAH_ANATOMY, "iph": IPH_ANATOMY}

EDH = ["epidural clot", "extradural blood", "epidural hematoma", "extradural hematoma", "epidural blood", "extradural collection", "acute epidural hemorrhage",
       "small left epidural hematoma", "right frontal extradural hematoma", "epidural hemorrhage"]


def cases():
    for frame, kinds in FRAMES.items():
        for kind in kinds:
            for b, a in itertools.product(BLOOD, ANATOMY[kind]):
                text = frame.replace("{B}", b[0].upper() + b[1:]).replace("{b}", b).replace("{a}", a)
                yield kind, frame, text, "Yes"
    # negated and uncertain, one frame each
    for kind in ("ivh", "sah", "iph"):
        for b, a in itertools.product(BLOOD[:6], ANATOMY[kind]):
            yield kind, "No {b} in the {a}.", f"No {b} in the {a}.", "No"
            yield kind, "Possible {b} in the {a}.", f"Possible {b} in the {a}.", "Yes"
    for e in EDH:
        yield "edh", "There is a {e}.", f"There is a {e}.", "Yes"
        yield "edh", "No {e}.", f"No {e.replace('small left ', '').replace('right frontal ', '')}.", "No"


SDH_LEAK = ("L_frontal_lobe", "L_parietal_lobe", "L_temporal_lobe", "L_occipital_lobe", "R_frontal_lobe", "R_parietal_lobe",
            "R_temporal_lobe", "R_occipital_lobe", "L_internal_appearence", "R_description", "R_acuity")


def main():
    nb = next((a for a in sys.argv[1:] if a.endswith(".ipynb")), os.path.join(HERE, "..", "NLP_v5.ipynb"))
    show = int(sys.argv[sys.argv.index("--show") + 1]) if "--show" in sys.argv else 40
    with contextlib.redirect_stdout(io.StringIO()):
        g = load_notebook(nb)
    total, fails = Counter(), defaultdict(list)
    for kind, frame, text, want in cases():
        report = "Left subdural hematoma. " + text
        with contextlib.redirect_stdout(io.StringIO()):
            row = g["final_output"](g["run_report"](report))
        col = "epidural_hemorrhage" if kind == "edh" else COLUMN[kind]
        got = str(row.get(col, "NR"))
        ok = (got.startswith("Yes") if want == "Yes" else got.startswith("No"))
        leak = [k for k in SDH_LEAK if str(row.get(k, "NR")) not in ("NR", "")]
        if row.get("laterality") != "Left":
            leak.append(f"laterality={row.get('laterality')}")
        total[kind] += 1
        if not ok or leak:
            fails[kind].append((frame, text, got, leak))
    n = sum(total.values()); f = sum(len(v) for v in fails.values())
    print(f"bleed sweep: {n - f}/{n} pass")
    for kind in total:
        print(f"  {kind}: {total[kind] - len(fails[kind])}/{total[kind]}")
        by_frame = Counter(fr for fr, *_ in fails[kind])
        for fr, c in by_frame.most_common():
            print(f"      {c:4} fail  {fr}")
    shown = 0
    for kind in fails:
        for frame, text, got, leak in fails[kind]:
            if shown >= show:
                break
            print(f"    [{kind}] {text}  -> {got} {('LEAK ' + ','.join(leak)) if leak else ''}")
            shown += 1
    return 0 if f == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
