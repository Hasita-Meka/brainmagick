
"""Read-out across seeds (guide step 8): per-seed reports, a pooled estimate and the zone.



w2v and envelope share one target space across seeds, so they are pooled the guide's way: the

per-window fractions are averaged over seeds, then bootstrapped (participants x clips). Deep

Mel's target space changes with the seed (its speech module is trained), so each seed keeps its

own even anchor, and the pooled estimate averages the per-seed estimates inside each bootstrap

replicate (the same participants and clips resampled for every seed)."""

import json

import sys



import numpy as np

import pandas as pd



from . import metrics as M

from . import stats as ST

from .report import load_anchor, model_report



R = "results/"

FAMILIES = {  # family: (one target space across seeds?, [(score name, seed, even anchor)])

    "w2v": (True, [("w2v", 1, "w2v"), ("w2v", 2, "w2v"), ("w2v", 3, "w2v")]),

    "envelope": (True, [("envelope", 1, None), ("envelope", 2, None), ("envelope", 3, None)]),

    "deepmel": (False, [("deepmel", 1, "deepmel"), ("deepmel2", 2, "deepmel2"),

                        ("deepmel3", 3, "deepmel3")]),

}

SHOW = ("F_easy", "F_hard", "R", "R_loud", "R_even", "p")





def zone(lo, hi):

    """The committed rule (predictions-v1): a zone only if p's whole 95% interval lies in it."""

    if hi < 0.33:

        return "loudness-driven"

    if lo > 0.67:

        return "beyond loudness"

    if 0.33 <= lo and hi <= 0.67:

        return "mixed"

    return "unresolved (interval crosses a boundary)"





def line(est):

    return "  ".join(f"{k} {v[0]:.3f} [{v[1]:.3f}, {v[2]:.3f}]"

                     for k, v in est.items() if k in SHOW and np.isfinite(v[0]))





def main(families, n_boot=2000):

    z, pool = np.load(R + "lineups.npz"), pd.read_csv(R + "pool.csv")

    true_ids, hard, band = z["true_ids"], z["hard"], z["band"]

    assert np.array_equal(true_ids, np.load(R + "true_ids.npy")), "lineups.npz and true_ids.npy disagree"

    eligible, overlap = np.load(R + "eligible.npy"), np.load(R + "overlap.npy")

    loud = load_anchor(R + "anchors_loud.npz")

    common = dict(true_ids=true_ids, eligible=eligible, overlap=overlap, hard=hard, band=band,

                  split=pool.split)

    for fam in families:

        shared, runs = FAMILIES[fam]

        per_seed = []

        print(f"===== {fam}")

        for name, seed, even in runs:

            S = np.load(f"{R}S_{name}_s{seed}_own.npy")

            assert S.shape[1] == len(true_ids), (name, S.shape)

            anchors = {"loud": loud}

            if even:

                anchors["even"] = load_anchor(f"{R}anchors_{even}.npz")

            summary, per_part = model_report(S, anchors=anchors, n_boot=n_boot, **common)

            json.dump(summary, open(f"{R}report_{name}_s{seed}.json", "w"), indent=2)

            per_part.to_csv(f"{R}participants_{name}_s{seed}.csv", index=False)

            est = {k: (summary[k], *summary[k + "_ci95"]) for k in SHOW if k in summary}

            split = json.dumps({k: round(v, 3) for k, v in summary["split_check"].items()})

            print(f"seed {seed}: {line(est)}")

            print(f"   top1/top10 paper {summary['top1_paper']:.3f}/{summary['top10_paper']:.3f}  "

                  f"top10 easy50 {summary['top10_easy50']:.3f}  hard50 {summary['top10_hard50']:.3f}  "

                  f"shuffled {summary['shuffled_control']:.3f}  split {split}")

            if "p" in est:

                print(f"   zone: {zone(est['p'][1], est['p'][2])}")

            fe, fh, _ = M.fractions(S, true_ids, eligible, hard)

            per_seed.append((fe, fh, anchors))

        if shared:

            fe = np.nanmean([s[0] for s in per_seed], axis=0)

            fh = np.nanmean([s[1] for s in per_seed], axis=0)

            point, ci, _ = ST.two_way_bootstrap(fe, fh, per_seed[0][2], n_boot=n_boot, seed=0)

            pooled = {k: (float(point[k]), float(ci.loc[0.025, k]), float(ci.loc[0.975, k]))

                      for k in point}

        else:

            rng = np.random.default_rng(0)

            P, T = per_seed[0][0].shape

            reps = []

            for _ in range(n_boot):

                pi, ti = rng.integers(0, P, P), rng.integers(0, T, T)

                reps.append(pd.DataFrame([ST.summarize(fe, fh, a, pi, ti)

                                          for fe, fh, a in per_seed]).mean())

            reps = pd.DataFrame(reps)

            point = pd.DataFrame([ST.summarize(fe, fh, a) for fe, fh, a in per_seed]).mean()

            pooled = {k: (float(point[k]), float(reps[k].quantile(0.025)),

                          float(reps[k].quantile(0.975))) for k in point.index}

        print(f"pooled: {line(pooled)}")

        if "p" in pooled:

            print(f"   zone: {zone(pooled['p'][1], pooled['p'][2])}")

        if fam == "envelope":

            r, (lo, hi) = pooled["R"][0], pooled["R_loud"][1:]

            verdict = "inside" if lo <= r <= hi else "OUTSIDE"

            print(f"   anchor check (guide 8.2): envelope R {r:.3f} {verdict} R_loud's interval [{lo:.3f}, {hi:.3f}]")

        json.dump(pooled, open(f"{R}readout_{fam}.json", "w"), indent=2)





if __name__ == "__main__":

    main(sys.argv[1:] or ["w2v", "envelope"])

