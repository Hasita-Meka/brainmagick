
"""Part 7 probes on wav2vec seed 1: evaluation only, on the trained model (guide 7.2).



    python -m ext.run_probes swap      # patch check, mean subject layer, five donor shuffles,

                                       # plus the sensor layout and the attention map

    python -m ext.run_probes regions   # patch check, five scalp regions, twenty random patches



Needs the evaluation-time ban added to ChannelMerger (bm/models/common.py). Region centres come

from results/regions.json if it exists, else ext.probes.REGIONS. Random patches are centred on

randomly chosen sensors rather than anywhere in the unit square (the guide's random_centers), so

each removes a number of sensors comparable to a region. Writes results/S_w2v_s1_<condition>.npy,

results/probe_conditions.json (sensors removed per condition), results/probe_patch_check.json,

results/sensor_layout.npz and results/attention_map.png."""

import contextlib

import json

import os

import sys



os.environ.setdefault("MPLBACKEND", "Agg")



import numpy as np

import pandas as pd

import torch



from .probes import REGIONS, derangement, plot_layout, region_removed, subject_layers_swapped

from .repo_hooks.export_scores import assemble, load, score_test_windows, window_table



SIG, NAME, SEED, RADIUS = "4395629c", "w2v", 1, 0.2

R = "results/"





def save_conditions(info):

    path = R + "probe_conditions.json"

    old = json.load(open(path)) if os.path.exists(path) else {}

    old.update(info)

    json.dump(old, open(path, "w"), indent=2)





def main(which):

    pool = pd.read_csv(R + "pool.csv")

    Yp = torch.from_numpy(np.load(f"{R}Y_{NAME}.npy")).cuda()

    solver, clip, loader, datasets = load(SIG)

    wins = window_table(datasets, pool)

    layer, attention = solver.model.subject_layers, solver.model.merger

    trained = np.load(R + "participants.npy")

    seen = {"w": []}



    def hook(module, inputs, output):

        if "names" not in seen:

            seen["names"] = list(inputs[1]._recordings[0].mne_info.ch_names)

            seen["positions"] = module.last_positions[0].cpu().numpy()

        seen["w"].append(module.last_weights.mean(dim=(0, 1)).cpu().numpy())



    def run(cond, ctx=None):

        with (ctx if ctx is not None else contextlib.nullcontext()):

            win, flat = score_test_windows(solver, clip, loader, wins, Yp)

        S, true_ids, parts = assemble(win, flat, len(pool))

        np.save(f"{R}S_{NAME}_s{SEED}_{cond}.npy", S)

        print(f"{cond}: saved {S.shape}", flush=True)

        return S, true_ids, parts



    h = attention.register_forward_hook(hook)

    S, true_ids, parts = run("own_patched")

    h.remove()

    ref = np.load(f"{R}S_{NAME}_s{SEED}_own.npy").astype(np.float32)

    new = S.astype(np.float32)

    ok = ~np.isnan(ref) & ~np.isnan(new)

    check = {"max_abs_diff": float(np.abs(ref[ok] - new[ok]).max()), "max_abs_score": float(np.abs(ref[ok]).max()),

             "same_missing": bool((np.isnan(ref) == np.isnan(new)).all()),

             "true_ids_equal": bool(np.array_equal(true_ids, np.load(R + "true_ids.npy"))),

             "participants_equal": bool(np.array_equal(parts, trained))}

    json.dump(check, open(R + "probe_patch_check.json", "w"), indent=2)

    print("patch check:", check, flush=True)



    pos = seen["positions"]

    names = seen["names"] + [""] * (len(pos) - len(seen["names"]))

    valid = ~(pos == -0.1).all(axis=1)   # PositionGetter.INVALID

    lengths = [len(x) for x in seen["w"]]

    common = max(set(lengths), key=lengths.count)

    w = np.mean([x for x in seen["w"] if len(x) == common], axis=0)

    regions = json.load(open(R + "regions.json")) if os.path.exists(R + "regions.json") else REGIONS

    np.savez(R + "sensor_layout.npz", positions=pos, names=np.array(names), weights=w, valid=valid)

    fig = plot_layout(pos[valid], names=[n for n, v in zip(names, valid) if v], weights=w[valid], regions=regions)

    fig.savefig(R + "attention_map.png", dpi=150)

    print(f"layout: {int(valid.sum())} valid sensors of {len(pos)}; attention map saved", flush=True)



    def removed(c):

        return int(((np.linalg.norm(pos - np.asarray(c, float), axis=1) <= RADIUS) & valid).sum())



    if which == "swap":

        conds = {"mean_layer": lambda: subject_layers_swapped(layer, trained, mean=True)}

        rng = np.random.default_rng(0)

        for k in range(5):

            d = derangement(trained, rng)

            conds[f"donor{k}"] = lambda d=d: subject_layers_swapped(layer, trained, donors=d)

        for cond, make in conds.items():

            run(cond, make())

    elif which == "regions":

        info = {}

        for name, c in regions.items():

            cond = "no_" + name.replace(" ", "_").replace("-", "_")

            info[cond] = {"center": [float(x) for x in c], "sensors_removed": removed(c)}

            print(cond, info[cond], flush=True)

            run(cond, region_removed(attention, c, RADIUS))

        rng = np.random.default_rng(0)

        for k, i in enumerate(rng.choice(np.flatnonzero(valid), size=20, replace=False)):

            c = pos[i]

            cond = f"random_patch{k}"

            info[cond] = {"center": [float(x) for x in c], "sensors_removed": removed(c)}

            run(cond, region_removed(attention, c, RADIUS))

        save_conditions(info)

        print("sensors removed:", {k: v["sensors_removed"] for k, v in info.items()})

    else:

        raise SystemExit("usage: python -m ext.run_probes swap|regions")





if __name__ == "__main__":

    main(sys.argv[1])

