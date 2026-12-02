
"""Read the Part 7 probes on wav2vec seed 1 (guide 7.4).



For every condition: F on easy and hard lineups and the paper-style top-10, the drop from the

model's own scores with a two-way bootstrap 95% interval, and a Wilcoxon signed-rank test across

participants (per-participant mean F_easy). Donor shuffles are averaged per window first. Each

scalp region is compared with the twenty random patches: the share of patches dropping as much.

Writes results/probes.json and results/fig_probes.png, and prints which sensors each region covers."""

import json

import os



os.environ.setdefault("MPLBACKEND", "Agg")



import numpy as np



from . import metrics as M

from . import stats as ST



R = "results/"





def per_window(name, true_ids, eligible, hard):

    path = f"{R}S_w2v_s1_{name}.npy"

    if not os.path.exists(path):

        return None

    S = np.load(path)

    fe, fh, _ = M.fractions(S, true_ids, eligible, hard)

    t = M.topk_paper(S, true_ids)[10]

    t = float(M.group(t)) if np.ndim(t) == 2 else float(np.nanmean(t))

    return fe, fh, t





def diff3(a, b):
    """ST.bootstrap_diff as (point, low, high), whichever form it returns."""
    r = ST.bootstrap_diff(a, b)
    if len(r) == 3:
        return float(r[0]), float(r[1]), float(r[2])
    return float(r[0]), float(r[1][0]), float(r[1][1])


def main():

    z = np.load(R + "lineups.npz")

    true_ids, hard = z["true_ids"], z["hard"]

    eligible = np.load(R + "eligible.npy")

    if os.path.exists(R + "probe_patch_check.json"):

        print("patch check:", json.load(open(R + "probe_patch_check.json")))

    fe0, fh0, t0 = per_window("own", true_ids, eligible, hard)

    out = {"own": {"F_easy": float(M.group(fe0)), "F_hard": float(M.group(fh0)), "top10_paper": t0}}

    rows = {}

    donors = [d for d in (per_window(f"donor{k}", true_ids, eligible, hard) for k in range(5)) if d is not None]

    if donors:

        rows["donor (5 shuffles)"] = (np.nanmean([d[0] for d in donors], axis=0),

                                      np.nanmean([d[1] for d in donors], axis=0),

                                      float(np.mean([d[2] for d in donors])))

    mean = per_window("mean_layer", true_ids, eligible, hard)

    if mean is not None:

        rows["mean layer"] = mean

    conds = json.load(open(R + "probe_conditions.json")) if os.path.exists(R + "probe_conditions.json") else {}

    for c in conds:

        r = per_window(c, true_ids, eligible, hard)

        if r is not None:

            rows[c] = r

    for name, (fe, fh, t) in rows.items():

        d, lo, hi = diff3(fe0, fe)

        dh, lo_h, hi_h = diff3(fh0, fh)

        out[name] = {"F_easy": float(M.group(fe)), "F_hard": float(M.group(fh)), "top10_paper": t,

                     "drop_F_easy": [float(d), float(lo), float(hi)],

                     "drop_F_hard": [float(dh), float(lo_h), float(hi_h)],

                     "wilcoxon_p": float(ST.paired_test(np.nanmean(fe0, 1), np.nanmean(fe, 1)).pvalue)}

        if name in conds:

            out[name]["sensors_removed"] = conds[name]["sensors_removed"]

    patches = np.asarray([out[c]["drop_F_easy"][0] for c in out if c.startswith("random_patch")])

    for c in [c for c in out if c.startswith("no_")]:

        if len(patches):

            out[c]["share_of_random_patches_dropping_as_much"] = float(np.mean(patches >= out[c]["drop_F_easy"][0]))

    if len(patches):

        out["random patches"] = {"n": int(len(patches)), "drop_F_easy_mean": float(patches.mean()),

                                 "range": [float(patches.min()), float(patches.max())]}

    json.dump(out, open(R + "probes.json", "w"), indent=2)



    o = out["own"]

    print("own: F_easy {:.3f}, F_hard {:.3f}, top-10 {:.1f}%".format(o["F_easy"], o["F_hard"], 100 * o["top10_paper"]))

    for name, v in out.items():

        if name in ("own", "random patches") or name.startswith("random_patch"):

            continue

        d, lo, hi = v["drop_F_easy"]

        dh, loh, hih = v["drop_F_hard"]

        extra = ""

        if "sensors_removed" in v:

            extra += ", {} sensors".format(v["sensors_removed"])

        if "share_of_random_patches_dropping_as_much" in v:

            extra += ", random patches dropping as much: {:.2f}".format(v["share_of_random_patches_dropping_as_much"])

        print("{}: F_easy {:.3f}, drop {:.3f} [{:.3f}, {:.3f}], Wilcoxon p {:.2g}; F_hard drop {:.3f} [{:.3f}, {:.3f}]; top-10 {:.1f}%{}".format(

            name, v["F_easy"], d, lo, hi, v["wilcoxon_p"], dh, loh, hih, 100 * v["top10_paper"], extra))

    if "random patches" in out:

        rp = out["random patches"]

        sens = [conds[c]["sensors_removed"] for c in conds if c.startswith("random_patch")]

        print("random patches: n {}, mean drop {:.3f}, range [{:.3f}, {:.3f}], sensors removed {} to {}".format(

            rp["n"], rp["drop_F_easy_mean"], rp["range"][0], rp["range"][1], min(sens), max(sens)))



    if os.path.exists(R + "sensor_layout.npz"):

        lay = np.load(R + "sensor_layout.npz")

        pos, names, valid = lay["positions"], lay["names"], lay["valid"]

        for c, v in conds.items():

            if c.startswith("no_"):

                inside = [str(n) for n, p, ok in zip(names, pos, valid)

                          if ok and np.linalg.norm(p - np.asarray(v["center"])) <= 0.2]

                print("{} covers: {}".format(c, ", ".join(inside)))

        pv, nv = pos[valid], names[valid]

        order = np.argsort(-pv[:, 1])

        print("layout (name x y), top to bottom: " + "; ".join("{} {:.2f} {:.2f}".format(nv[k], pv[k, 0], pv[k, 1]) for k in order))



    try:

        import matplotlib.pyplot as plt

        fig, (a1, a2) = plt.subplots(1, 2, figsize=(11.5, 4.2))

        sw = [n for n in ("donor (5 shuffles)", "mean layer") if n in out]

        for k, n in enumerate(sw):

            d, lo, hi = out[n]["drop_F_easy"]

            a1.errorbar(d, k, xerr=[[d - lo], [hi - d]], fmt="o", capsize=4, color="#1f5fa8")

        a1.axvline(0, color="k", lw=1)

        a1.set_yticks(range(len(sw))); a1.set_yticklabels(sw); a1.invert_yaxis()

        a1.set_xlabel("Drop in F_easy from each participant's own subject layer")

        a1.set_title("Subject-layer swap (wav2vec seed 1)")

        regs = [c for c in out if c.startswith("no_")]

        if len(patches):

            a2.scatter(patches, [len(regs)] * len(patches), color="#999999", s=18)

        for k, c in enumerate(regs):

            d, lo, hi = out[c]["drop_F_easy"]

            a2.errorbar(d, k, xerr=[[d - lo], [hi - d]], fmt="o", capsize=4, color="#c0392b")

        labels = ["{} ({})".format(c[3:].replace("_", " "), out[c].get("sensors_removed", "?")) for c in regs]

        if len(patches):

            labels.append("random patches")

        a2.set_yticks(range(len(labels))); a2.set_yticklabels(labels); a2.invert_yaxis()

        a2.axvline(0, color="k", lw=1)

        a2.set_xlabel("Drop in F_easy with the region removed from attention")

        a2.set_title("Scalp regions against random patches (sensors removed)")

        fig.tight_layout(); fig.savefig(R + "fig_probes.png", dpi=200)

        print("fig_probes.png written")

    except Exception as e:

        print("probe figure failed:", repr(e))





if __name__ == "__main__":

    main()

