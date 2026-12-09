# ===================== CELL 1: area indicators =====================
# (paste below the explore notebook and run after it: uses load, col, items, num, acuity_group, lca, entropy, DATA, OUT_FOLDER)
import numpy as np
import pandas as pd

t = load(DATA)
X = items(t)
strat = col(t, "stratum").replace("", "all")

thick = pd.concat([col(t, "L_thickness_mm").map(num), col(t, "R_thickness_mm").map(num)], axis=1).max(axis=1)
shift = col(t, "midline_shift_mm").map(num)

A = pd.DataFrame(index=t.index)
# hematoma size
A["thickness"] = pd.cut(thick, [-1, 9.99, 19.99, 1e9], labels=["<10 mm", "10-19 mm", ">=20 mm"]).astype(str).replace("nan", "NR")
A["bilateral"] = np.where(X["SDH bilateral"] == 1, "yes", "no")
A["falx/tentorium"] = np.where((X["falx SDH"] + X["tentorium SDH"]) > 0, "yes", "no")
# hematoma age
A["acuity"] = acuity_group(t)
# mass effect - separate items (version A)
A["sulcal effacement"] = np.where(X["sulcal effacement"] == 1, "yes", "no")
A["ventricle effacement"] = np.where(X["ventricle effacement"] == 1, "yes", "no")
A["midline shift"] = np.select([shift >= 5, X["midline shift"] == 1], [">=5 mm", "<5 mm / mm NR"], "none")
A["herniation"] = np.where(X["herniation"] == 1, "yes", "no")
# mass effect - ordered score (version B): worst finding
A["mass effect score"] = np.select(
    [(shift >= 5) | (X["herniation"] == 1), X["midline shift"] == 1, X["ventricle effacement"] == 1,
     (X["sulcal effacement"] == 1) | (X["mass effect"] == 1)],
    ["4 shift>=5 / herniation", "3 shift<5", "2 ventricle effacement", "1 sulcal / mass effect"], "0 none")
# mass effect without the shift (version C, where the shift goes into shift-vs-size)
A["effacement score"] = np.select(
    [X["herniation"] == 1, X["ventricle effacement"] == 1, (X["sulcal effacement"] == 1) | (X["mass effect"] == 1)],
    ["3 herniation", "2 ventricle effacement", "1 sulcal / mass effect"], "0 none")
# shift relative to hematoma size
s = shift.fillna(0)
A["shift vs size"] = np.select(
    [thick.isna(), (X["midline shift"] == 1) & shift.isna(), s >= thick + 3, (thick >= 10) & (s < 3)],
    ["size NR", "shift mm NR", "disproportionate (shift >= size + 3 mm)", "buffered (>=10 mm, shift < 3 mm)"], "proportional")
# brain injury
blood = X[["contusion", "parenchymal hemorrhage", "subarachnoid hemorrhage", "intraventricular hemorrhage", "epidural hemorrhage"]].sum(axis=1)
A["other intracranial blood"] = np.select([blood >= 2, blood == 1], ["2+ types", "1 type"], "none")
# skull and soft tissue
A["trauma level"] = np.select(
    [X["skull base fracture"] == 1, (X["calvarial/facial fracture"] == 1) | (X["skull fracture (any)"] == 1),
     (X[["scalp hematoma", "soft tissue lesion", "orbital lesion"]].sum(axis=1) > 0)],
    ["3 skull base fracture", "2 calvarial/facial fracture", "1 scalp/soft tissue/orbit"], "0 none")
# brain reserve
aging = X["cerebral atrophy"] + X["microangiopathy"]
A["aging"] = np.select([aging == 2, aging == 1], ["both", "atrophy or microangiopathy"], "none")

A.insert(0, "stratum", strat)
A.to_csv(f"{OUT_FOLDER}/9_area_indicators.csv", index=False)
print(f"{len(A)} reports")
for c in A.columns[1:]:
    print(f"\n{c}:\n" + (pd.crosstab(A[c], A["stratum"], margins=True, margins_name="all")).to_string())


# ===================== CELL 2: three versions of the latent class model =====================
VERSIONS = {
    "A separate mass-effect items": ["thickness", "bilateral", "falx/tentorium", "acuity", "sulcal effacement", "ventricle effacement",
                                     "midline shift", "herniation", "other intracranial blood", "trauma level", "aging"],
    "B mass-effect score": ["thickness", "bilateral", "falx/tentorium", "acuity", "mass effect score",
                            "other intracranial blood", "trauma level", "aging"],
    "C score + shift vs size": ["thickness", "bilateral", "falx/tentorium", "acuity", "effacement score", "shift vs size",
                                "other intracranial blood", "trauma level", "aging"],
}
MAX_CLASSES = 6

def fit_version(name, use):
    codes = {c: pd.Categorical(A[c].astype(str)) for c in use}
    Z = [codes[c].codes for c in use]
    rows, models = [], {}
    for k in range(1, MAX_CLASSES + 1):
        ll, p, post, pi, rho = lca(Z, k)
        rows.append({"version": name, "classes": k, "BIC": round(-2 * ll + p * np.log(len(A)), 1), "loglik": round(ll, 1),
                     "parameters": p, "entropy": round(entropy(post), 2), "smallest class %": round(pi.min() * 100, 1)})
        models[k] = (post, pi, rho, codes)
    return pd.DataFrame(rows), models

fits, all_models = [], {}
for name, use in VERSIONS.items():
    f, m = fit_version(name, use)
    fits.append(f); all_models[name] = (use, m)
fits = pd.concat(fits, ignore_index=True)
fits.to_csv(f"{OUT_FOLDER}/10_lca_versions_fit.csv", index=False)
print("Fit of each version (lower BIC = better within a version; entropy near 1 = clear classes;\n"
      "BIC is NOT comparable between versions - they use different indicators)\n")
print(fits.pivot(index="classes", columns="version", values="BIC").to_string())
print("\nentropy:\n" + fits.pivot(index="classes", columns="version", values="entropy").to_string())
print("\nsmallest class %:\n" + fits.pivot(index="classes", columns="version", values="smallest class %").to_string())


# ===================== CELL 3: what the classes look like =====================
# set how many classes to show per version (default: the best BIC of each version)
SHOW = {name: int(fits[fits.version == name].sort_values("BIC").iloc[0]["classes"]) for name in VERSIONS}
# e.g. SHOW = {"A separate mass-effect items": 3, "B mass-effect score": 3, "C score + shift vs size": 3}

for name, k in SHOW.items():
    use, models = all_models[name]
    post, pi, rho, codes = models[k]
    cls = post.argmax(axis=1) + 1
    print("=" * 100 + f"\n{name}: {k} classes\n" + "=" * 100)
    prof = []
    for c, r in zip(use, rho):
        for li, level in enumerate(codes[c].categories):
            if level in ("no", "none", "0 none", "NR"):
                continue                                   # show what is present; the rest is its complement
            prof.append({"indicator": c, "value": level,
                         **{f"class {j + 1} ({pi[j] * 100:.0f}%)": round(r[j, li] * 100) for j in range(k)}})
    prof = pd.DataFrame(prof)
    prof.to_csv(f"{OUT_FOLDER}/11_profiles_{name.split()[0]}_{k}classes.csv", index=False)
    print(prof.to_string(index=False))
    print("\nclasses x stratum:\n" + pd.crosstab(pd.Series(cls, name="class"), A["stratum"]).to_string() + "\n")
