"""
Explore which extracted variables go together, build candidate indicators for
clustering, and fit a quick latent class model. Works on the extraction-app CSV
(human) or on the NLP results (same column names). No report text is used.

    python analysis/explore_indicators.py EXTRACTION.csv [OUT_FOLDER]

Writes to OUT_FOLDER (default: explore_out/):
  1_prevalence.csv          each item: % present, overall and by stratum
  2_item_correlation.csv/png    phi correlation between items (which go together)
  3_item_dendrogram.png     items clustered by how often they occur together
  4_indicators.csv          the candidate indicators per report (composites)
  5_indicator_prevalence.csv    composites by stratum
  6_lca_fit.csv             latent class models with 1-6 classes (BIC, entropy)
  7_lca_profiles.csv        what each class looks like (best BIC model)
  8_lca_by_stratum.csv      classes x stratum (trauma / non-trauma)

With about 100 reports this is for EXPLORING only: which items are common, which
move together, whether the hand-made groups hold. The final classes should be
fitted on the full NLP cohort.
"""
import os
import re
import sys

import numpy as np
import pandas as pd

ABSENT = {"", "nr", "na", "nan", "none", "no", "no ns", "no acute", "clear", "false"}


def present(v):
    return str(v).strip().lower() not in ABSENT


def num(v):
    try:
        return float(str(v).strip())
    except ValueError:
        return np.nan


def load(path):
    t = pd.read_csv(path, dtype=str, keep_default_na=False)
    t.columns = [re.sub(r"\s+", " ", c).strip() for c in t.columns]
    if "usable" in t.columns:
        t = t[t["usable"].str.upper() != "FALSE"]
    return t.reset_index(drop=True)


def col(t, name):
    """a column whatever its spacing ('territorial_ infarct', 'laterality ')"""
    want = re.sub(r"[\s_]+", "", name.lower())
    for c in t.columns:
        if re.sub(r"[\s_]+", "", c.lower()) == want:
            return t[c]
    return pd.Series([""] * len(t), index=t.index)


def items(t):
    """one yes/no column per finding (side columns combined)"""
    P = lambda name: col(t, name).map(present)
    either = lambda a, b: P(a) | P(b)
    X = pd.DataFrame({
        "SDH bilateral": col(t, "laterality").str.strip().str.lower().eq("bilateral"),
        "SDH mixed density": either("L_mixed_density", "R_mixed_density"),
        "SDH hyperdense": either("L_hyperdense", "R_hyperdense"),
        "SDH hypodense": either("L_hypodense", "R_hypodense"),
        "SDH septations/layering": either("L_internal_appearence", "R_internal_appearence"),
        "SDH holohemispheric": either("L_holohemispheric _ hematoma", "R_holohemispheric _ hematoma"),
        "falx SDH": P("parafalcine_hematoma"),
        "tentorium SDH": P("tentorium_hematoma"),
        "mass effect": P("mass_effect_present"),
        "midline shift": P("midline_shift_present") | col(t, "midline_shift_mm").map(lambda v: num(v) > 0),
        "sulcal effacement": P("effacement_sulci"),
        "ventricle effacement": P("effacement_lateral_ventricle") | P("effacement_third_ventricle") | P("effacement_ventricular_system"),
        "herniation": P("herniation_subfalcine") | P("herniation_uncal") | P("herniation_transtentorial") | P("herniation_tonsillar"),
        "hydrocephalus": P("hydrocephalus"),
        "contusion": P("parenchymal_contusion") | P("parenchymal_contusion_present"),
        "parenchymal hemorrhage": P("parenchymal_hemorrhage"),
        "subarachnoid hemorrhage": P("subarachnoid_hemorrhage"),
        "intraventricular hemorrhage": P("intraventricular_hemorrhage"),
        "epidural hemorrhage": P("epidural_hemorrhage"),
        "parenchymal edema": P("parenchymal_edema"),
        "skull fracture (any)": P("fracture_location") | col(t, "bony_lesion").str.strip().str.lower().eq("yes"),
        "skull base fracture": col(t, "fracture_location").str.contains("Skull base", case=False),
        "calvarial/facial fracture": col(t, "fracture_location").str.contains("Calvarial|Facial", case=False),
        "scalp hematoma": P("scalp_hematoma"),
        "soft tissue lesion": P("soft_tissue_lesion"),
        "orbital lesion": P("orbital_lesion"),
        "cerebral atrophy": P("cerebral_atrophy"),
        "microangiopathy": P("microangiopathy"),
        "encephalomalacia": P("encephalomalacia"),
        "chronic infarct": col(t, "territorial_ infarct").str.contains("Chronic") | col(t, "lacune_infarct").str.contains("Chronic")
                           | col(t, "unspecified__infarct").str.contains("Chronic"),
        "ventricular prominence": P("l_ventricular_prominence"),
        "sinus/mastoid blood or fluid": pd.concat([col(t, c).str.contains("Hemorrhage|Fluid", case=False)
                                                   for c in ("paranal_sinuses", "mastoid_air_cells", "sphenoid_sinus", "ethmoid_sinus", "maxillary_sinus")], axis=1).any(axis=1),
    })
    return X.astype(int)


def acuity_group(t):
    vals = (col(t, "L_acuity") + "|" + col(t, "R_acuity")).str.lower()
    def g(v):
        if "on chronic" in v or "on subacute" in v:
            return "mixed age"
        if "acute" in v.replace("subacute", ""):
            return "acute"
        if "subacute" in v:
            return "subacute"
        if "chronic" in v:
            return "chronic"
        return "NR"
    return vals.map(g)


def indicators(t, X):
    """candidate indicators for the clustering (composites, one row per report)"""
    thick = pd.concat([col(t, "L_thickness_mm").map(num), col(t, "R_thickness_mm").map(num)], axis=1).max(axis=1)
    shift = col(t, "midline_shift_mm").map(num)
    D = pd.DataFrame(index=t.index)
    D["laterality"] = np.where(X["SDH bilateral"] == 1, "bilateral", "unilateral/NR")
    D["max thickness"] = pd.cut(thick, [-1, 9.99, 19.99, 1e9], labels=["<10 mm", "10-19 mm", ">=20 mm"]).astype(str).replace("nan", "NR")
    D["acuity"] = acuity_group(t)
    D["mixed density"] = X["SDH mixed density"]
    D["falx/tentorium"] = ((X["falx SDH"] + X["tentorium SDH"]) > 0).astype(int)
    # mass effect: separate yes/no items (as decided), plus an ordered version to compare
    D["sulcal effacement"] = X["sulcal effacement"]
    D["ventricle effacement"] = X["ventricle effacement"]
    D["midline shift"] = np.select([shift >= 5, (shift > 0) | (X["midline shift"] == 1)], [">=5 mm", "<5 mm / NS"], "none/NR")
    D["herniation"] = X["herniation"]
    D["mass effect order (0-4)"] = np.select(
        [X["herniation"].eq(1) | (shift >= 10), X["midline shift"].eq(1), X["ventricle effacement"].eq(1),
         X["sulcal effacement"].eq(1) | X["mass effect"].eq(1)], [4, 3, 2, 1], 0)
    # your groups
    D["other intracranial bleed (any)"] = (X[["contusion", "parenchymal hemorrhage", "subarachnoid hemorrhage", "intraventricular hemorrhage", "epidural hemorrhage"]].sum(axis=1) > 0).astype(int)
    D["other bleed count"] = X[["contusion", "parenchymal hemorrhage", "subarachnoid hemorrhage", "intraventricular hemorrhage", "epidural hemorrhage"]].sum(axis=1)
    D["extracranial trauma (0-3)"] = np.select(
        [X["skull base fracture"].eq(1), X["calvarial/facial fracture"].eq(1) | X["skull fracture (any)"].eq(1),
         (X[["scalp hematoma", "soft tissue lesion", "orbital lesion"]].sum(axis=1) > 0)], [3, 2, 1], 0)
    D["brain aging (atrophy/microangiopathy)"] = ((X["cerebral atrophy"] + X["microangiopathy"]) > 0).astype(int)
    D["old brain injury (encephalomalacia/chronic infarct)"] = ((X["encephalomalacia"] + X["chronic infarct"]) > 0).astype(int)
    return D


# ---------------- latent class analysis (categorical indicators, EM) ----------------

def lca(Z, k, starts=30, iters=500, seed=0):
    """Z: list of integer-coded columns. Returns (loglik, n_params, posterior, class sizes, item probs)."""
    rng = np.random.default_rng(seed)
    n = len(Z[0]); levels = [int(z.max()) + 1 for z in Z]
    onehot = [np.eye(L)[z] for z, L in zip(Z, levels)]
    best = None
    for _ in range(starts):
        pi = rng.dirichlet(np.ones(k))
        rho = [rng.dirichlet(np.ones(L), size=k) for L in levels]
        prev = -np.inf
        for _ in range(iters):
            logp = np.log(pi)[None, :] + sum(oh @ np.log(r.T + 1e-12) for oh, r in zip(onehot, rho))
            m = logp.max(axis=1, keepdims=True)
            ll = float((m[:, 0] + np.log(np.exp(logp - m).sum(axis=1))).sum())
            post = np.exp(logp - m); post /= post.sum(axis=1, keepdims=True)
            pi = post.mean(axis=0) + 1e-12; pi /= pi.sum()
            rho = [(post.T @ oh + 0.01) / (post.sum(axis=0)[:, None] + 0.01 * oh.shape[1]) for oh in onehot]
            if abs(ll - prev) < 1e-6:
                break
            prev = ll
        if best is None or ll > best[0]:
            best = (ll, post, pi, rho)
    ll, post, pi, rho = best
    n_params = (k - 1) + k * sum(L - 1 for L in levels)
    return ll, n_params, post, pi, rho


def entropy(post):
    k = post.shape[1]
    if k == 1:
        return 1.0
    e = -(post * np.log(post + 1e-12)).sum()
    return float(1 - e / (len(post) * np.log(k)))


def main():
    path = sys.argv[1]
    out = sys.argv[2] if len(sys.argv) > 2 else "explore_out"
    os.makedirs(out, exist_ok=True)
    t = load(path)
    strat = col(t, "stratum").replace("", "all")
    X = items(t)
    print(f"{len(t)} reports | strata: {strat.value_counts().to_dict()}")

    prev = pd.DataFrame({"all %": X.mean() * 100})
    for s in strat.unique():
        prev[f"{s} %"] = X[strat == s].mean() * 100
    sets = col(t, "set").replace("", "validation")
    if sets.nunique() > 1:
        print(f"sets: {sets.value_counts().to_dict()}")
        for s in sets.unique():
            prev[f"{s} set %"] = X[sets == s].mean() * 100
    prev = prev.round(1).sort_values("all %", ascending=False)
    prev.to_csv(f"{out}/1_prevalence.csv")
    print("\nPrevalence (%):\n" + prev.to_string())

    keep = X.columns[(X.mean() >= 0.05) & (X.mean() <= 0.95)]       # too rare / too common carry no grouping information
    C = X[keep].corr()                                               # Pearson on 0/1 = phi
    C.round(2).to_csv(f"{out}/2_item_correlation.csv")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from scipy.cluster.hierarchy import dendrogram, linkage
        from scipy.spatial.distance import squareform
        fig, ax = plt.subplots(figsize=(11, 9))
        im = ax.imshow(C.values, cmap="RdBu_r", vmin=-1, vmax=1)
        ax.set_xticks(range(len(keep))); ax.set_xticklabels(keep, rotation=90, fontsize=8)
        ax.set_yticks(range(len(keep))); ax.set_yticklabels(keep, fontsize=8)
        fig.colorbar(im, ax=ax, label="phi"); ax.set_title("Which findings occur together")
        fig.tight_layout(); fig.savefig(f"{out}/2_item_correlation.png", dpi=150); plt.close(fig)
        dist = squareform((1 - C.fillna(0).values).clip(0), checks=False)
        fig, ax = plt.subplots(figsize=(10, 6))
        dendrogram(linkage(dist, "average"), labels=list(keep), orientation="right", ax=ax, leaf_font_size=8)
        ax.set_title("Findings clustered by co-occurrence (closer = occur together more)")
        fig.tight_layout(); fig.savefig(f"{out}/3_item_dendrogram.png", dpi=150); plt.close(fig)
    except Exception as e:                                           # plots are optional
        print(f"(plots skipped: {e})")
    pairs = C.where(np.triu(np.ones(C.shape, bool), 1)).stack().sort_values(ascending=False)
    print("\nStrongest pairs (phi):\n" + pairs.head(15).round(2).to_string())

    D = indicators(t, X)
    D.insert(0, "stratum", strat)
    D.to_csv(f"{out}/4_indicators.csv", index=False)
    rows = []
    for c in D.columns[1:]:
        for v, share in D.groupby("stratum")[c].value_counts(normalize=True).items():
            rows.append({"indicator": c, "stratum": v[0], "value": v[1], "%": round(share * 100, 1)})
    pd.DataFrame(rows).to_csv(f"{out}/5_indicator_prevalence.csv", index=False)

    # LCA on the composite indicators (not the mass-effect order, which repeats its parts)
    use = ["laterality", "max thickness", "acuity", "mixed density", "falx/tentorium", "sulcal effacement", "ventricle effacement",
           "midline shift", "herniation", "other intracranial bleed (any)", "extracranial trauma (0-3)",
           "brain aging (atrophy/microangiopathy)", "old brain injury (encephalomalacia/chronic infarct)"]
    codes = {c: pd.Categorical(D[c].astype(str)) for c in use}
    Z = [codes[c].codes for c in use]
    fits, models = [], {}
    for k in range(1, 7):
        ll, p, post, pi, rho = lca(Z, k)
        fits.append({"classes": k, "loglik": round(ll, 1), "parameters": p, "BIC": round(-2 * ll + p * np.log(len(t)), 1),
                     "entropy": round(entropy(post), 2), "smallest class %": round(pi.min() * 100, 1)})
        models[k] = (post, pi, rho)
    fits = pd.DataFrame(fits); fits.to_csv(f"{out}/6_lca_fit.csv", index=False)
    print("\nLatent class models (lower BIC = better; entropy near 1 = clear classes):\n" + fits.to_string(index=False))
    k = int(fits.loc[fits["BIC"].idxmin(), "classes"])
    post, pi, rho = models[k]
    prof = []
    for c, r in zip(use, rho):
        for li, level in enumerate(codes[c].categories):
            prof.append({"indicator": c, "value": level, **{f"class {j + 1} ({pi[j] * 100:.0f}%)": round(r[j, li] * 100, 1) for j in range(k)}})
    pd.DataFrame(prof).to_csv(f"{out}/7_lca_profiles.csv", index=False)
    cls = post.argmax(axis=1) + 1
    tab = pd.crosstab(pd.Series(cls, name="class"), strat.rename("stratum"))
    tab.to_csv(f"{out}/8_lca_by_stratum.csv")
    print(f"\nBest BIC: {k} classes. Classes x stratum:\n{tab.to_string()}")
    print(f"\nFiles in {out}/")


if __name__ == "__main__":
    main()
