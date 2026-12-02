
"""Diagnostics for the lineup read-out (run after ext/readout.py).

1. Anchor validation (guide 8.2) for the envelope model in three loudness spaces: the committed

   slow-envelope anchor, the raw-envelope anchor (the committed robustness check), and an

   isotropic reader of the envelope model's own target space (from G_envelope).

2. Robustness: wav2vec and Deep Mel p with the raw-envelope anchor.

3. wav2vec minus Deep Mel: paired differences in F_easy, R and p (same bootstrap resamples).

4. The shuffled control by distance between the window's clip and the paired clip."""

import json

import os



import numpy as np

import pandas as pd



from . import metrics as M

from . import stats as ST

from .readout import FAMILIES

from .report import load_anchor



R = "results/"

N_BOOT = 2000

_cache = {}





def anchor(name):

    if name not in _cache:

        _cache[name] = load_anchor(f"{R}anchors_{name}.npz")

    return _cache[name]





def ci(x):

    x = pd.Series(x).dropna()

    return [round(float(x.quantile(0.025)), 3), round(float(x.quantile(0.975)), 3)]





def per_seed_fractions(fam, true_ids, eligible, hard):

    out = []

    for name, seed, even in FAMILIES[fam][1]:

        S = np.load(f"{R}S_{name}_s{seed}_own.npy")

        fe, fh, _ = M.fractions(S, true_ids, eligible, hard)

        out.append((fe, fh, even))

    return out





def pooled(fam, per_seed, loud_name):

    """Point estimate and bootstrap replicates; every call uses the same resamples (seed 0),

    matching ext/readout.py, so replicates of two families can be differenced."""

    shared = FAMILIES[fam][0]

    mk = lambda even: dict({"loud": anchor(loud_name)}, **({"even": anchor(even)} if even else {}))

    P, T = per_seed[0][0].shape

    rng = np.random.default_rng(0)

    idx = [(rng.integers(0, P, P), rng.integers(0, T, T)) for _ in range(N_BOOT)]

    if shared:

        fe = np.nanmean([s[0] for s in per_seed], axis=0)

        fh = np.nanmean([s[1] for s in per_seed], axis=0)

        a = mk(per_seed[0][2])

        point = pd.Series(ST.summarize(fe, fh, a))

        reps = pd.DataFrame([ST.summarize(fe, fh, a, pi, ti) for pi, ti in idx])

    else:

        anchors = [mk(e) for _, _, e in per_seed]

        point = pd.DataFrame([ST.summarize(fe, fh, a) for (fe, fh, _), a in zip(per_seed, anchors)]).mean()

        reps = pd.DataFrame([pd.DataFrame([ST.summarize(fe, fh, a, pi, ti)

                                           for (fe, fh, _), a in zip(per_seed, anchors)]).mean()

                             for pi, ti in idx])

    return point, reps





def main():

    z = np.load(R + "lineups.npz")

    true_ids, hard = z["true_ids"], z["hard"]

    eligible, overlap = np.load(R + "eligible.npy"), np.load(R + "overlap.npy")

    pool = pd.read_csv(R + "pool.csv")

    fr = {fam: per_seed_fractions(fam, true_ids, eligible, hard) for fam in ("w2v", "deepmel", "envelope")}

    out = {}



    print("== 1. Envelope anchor check (committed criterion: R inside the anchor's interval)")

    spaces = [("slow envelope (committed)", "loud"), ("raw envelope", "loud_raw")]

    if os.path.exists(R + "anchors_envelope.npz"):

        spaces.append(("envelope model's own target", "envelope"))

    out["anchor_check"] = {}

    for label, nm in spaces:

        point, reps = pooled("envelope", fr["envelope"], nm)

        lo, hi = ci(reps["R_loud"])

        res = {"R": round(float(point["R"]), 3), "R_ci": ci(reps["R"]),

               "R_anchor": round(float(point["R_loud"]), 3), "R_anchor_ci": [lo, hi],

               "R_minus_anchor": round(float(point["R"] - point["R_loud"]), 3),

               "R_minus_anchor_ci": ci(reps["R"] - reps["R_loud"]),

               "passes": bool(lo <= point["R"] <= hi)}

        out["anchor_check"][nm] = res

        print(f"  {label}: envelope R {res['R']} {res['R_ci']} vs anchor {res['R_anchor']} {res['R_anchor_ci']}"

              f" -> {'inside' if res['passes'] else 'OUTSIDE'}; R - anchor {res['R_minus_anchor']} {res['R_minus_anchor_ci']}")



    print("== 2. p with the slow (committed) and raw-envelope loudness anchors")

    slow = {}

    out["raw_anchor"] = {}

    for fam in ("w2v", "deepmel"):

        for nm in ("loud", "loud_raw"):

            point, reps = pooled(fam, fr[fam], nm)

            if nm == "loud":

                slow[fam] = (point, reps)

            res = {"p": round(float(point["p"]), 3), "p_ci": ci(reps["p"]),

                   "R_loud": round(float(point["R_loud"]), 3)}

            out["raw_anchor"][f"{fam}_{nm}"] = res

            print(f"  {fam}, {nm}: p {res['p']} {res['p_ci']} (R_loud {res['R_loud']})")



    print("== 3. wav2vec minus Deep Mel (paired over the same resamples)")

    (pw, rw), (pdm, rdm) = slow["w2v"], slow["deepmel"]

    out["w2v_minus_deepmel"] = {}

    for k in ("F_easy", "R", "p"):

        res = {"diff": round(float(pw[k] - pdm[k]), 3), "ci": ci(rw[k] - rdm[k])}

        out["w2v_minus_deepmel"][k] = res

        print(f"  {k}: {res['diff']} {res['ci']}")



    print("== 4. Shuffled control by distance (F of a non-overlapping test clip; chance 0.5)")

    seg, on = pool.seg.to_numpy(), pool.onset.to_numpy(float)

    out["shuffled_by_distance"] = {}

    for name, seed in (("w2v", 1), ("deepmel", 1), ("envelope", 1)):

        S = np.load(f"{R}S_{name}_s{seed}_own.npy")

        acc = {"same file, 3-10 s": [], "same file, >10 s": [], "other file": []}

        for t, i in enumerate(true_ids):

            s = S[:, t, :].astype(np.float32)

            s = s[~np.isnan(s[:, i])]

            if not len(s):

                continue

            for j in true_ids:

                if overlap[i, j]:

                    continue

                d = s[:, np.flatnonzero(eligible[j] & ~overlap[i])]

                tj = s[:, [j]]

                f = float(((d < tj).mean(1) + 0.5 * (d == tj).mean(1)).mean())

                key = ("other file" if seg[j] != seg[i]

                       else "same file, 3-10 s" if abs(on[j] - on[i]) < 10 else "same file, >10 s")

                acc[key].append(f)

        res = {k: {"F": round(float(np.mean(v)), 3), "pairs": len(v)} for k, v in acc.items() if v}

        res["all pairs"] = {"F": round(float(np.mean(sum(acc.values(), []))), 3),

                            "pairs": sum(len(v) for v in acc.values())}

        out["shuffled_by_distance"][f"{name}_s{seed}"] = res

        print(f"  {name} s{seed}: " + "; ".join(f"{k} {v['F']} (n={v['pairs']})" for k, v in res.items()))



    json.dump(out, open(R + "diagnostics.json", "w"), indent=2)





if __name__ == "__main__":

    main()

