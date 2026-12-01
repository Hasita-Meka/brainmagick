
"""Guide 5.3 check, per window: pool targets against the targets the loss sees.

    python -m ext.repo_hooks.check_targets <signature> <name>

Prints the gap distribution, where the gaps are (by the matched clip's pool tag and by
participant), the worst windows, and whether shifting the pool target by a few samples
closes the gap (a timing offset) or not (different audio context or normalization).
"""
import sys

import numpy as np
import pandas as pd
import torch

from ext.repo_hooks.export_scores import load, window_table


def rel(a, b):
    return (a - b).flatten(1).norm(dim=1) / a.flatten(1).norm(dim=1)


def main(sig, name):
    pool = pd.read_csv("results/pool.csv")
    Yp = torch.from_numpy(np.load(f"results/Y_{name}.npy")).cuda()
    solver, clip, loader, datasets = load(sig)
    wins = window_table(datasets, pool)
    wins["uid"] = np.repeat([d.recording.subject_uid for d in datasets], [len(d) for d in datasets])
    builder = solver.datasets.test.datasets[0].features
    keys = solver.used_features.keys()
    out, pos = [], 0
    with torch.no_grad():
        for batch in loader:
            n = len(batch.meg)
            info = wins.iloc[pos:pos + n].reset_index(drop=True)
            pos += n
            x = builder.extract_features(batch.features, keys)
            Z, Yb, _, reject = solver._process_batch(batch.replace(features=x))
            if Z is None:
                continue
            info = info[reject.cpu().numpy()].reset_index(drop=True)
            keep = (info["clip"] >= 0).to_numpy()
            if not keep.any():
                continue
            k = torch.as_tensor(keep, device=Yb.device)
            Yb, info = Yb[k].float(), info[keep].reset_index(drop=True)
            Yc = Yp[torch.as_tensor(info["clip"].to_numpy(), device=Yp.device)].float()
            info["gap"] = rel(Yb, Yc).cpu().numpy()
            T = Yb.shape[-1]
            shifted = []
            for s in range(-3, 4):
                a = Yb[..., max(s, 0):T + min(s, 0)]
                b = Yc[..., max(-s, 0):T + min(-s, 0)]
                shifted.append(rel(a, b))
            shifted = torch.stack(shifted, dim=1)
            info["best_shift"] = (shifted.argmin(dim=1) - 3).cpu().numpy()
            info["gap_at_best"] = shifted.min(dim=1).values.cpu().numpy()
            out.append(info)
    e = pd.concat(out, ignore_index=True)
    e["tag"] = pool["split"].to_numpy()[e["clip"].to_numpy()]
    first = datasets[0].recording.subject_uid
    print("windows checked:", len(e))
    print("gap quantiles (50, 90, 99, max):", np.round(np.quantile(e["gap"], [0.5, 0.9, 0.99, 1.0]), 4))
    print("share of windows with gap > 1e-3:", round(float((e["gap"] > 1e-3).mean()), 3))
    print("gap by the matched clip's pool tag:")
    print(e.groupby("tag")["gap"].agg(["count", "median", "max"]).round(4).to_string())
    print("median gap, participant", first, "vs the rest:",
          round(float(e[e["uid"] == first]["gap"].median()), 4),
          round(float(e[~(e["uid"] == first)]["gap"].median()), 4))
    bad = e[e["gap"] > 1e-3]
    if len(bad):
        print("best shift (samples) among windows with gap > 1e-3:", bad["best_shift"].value_counts().to_dict())
        print("their median gap after the best shift:", round(float(bad["gap_at_best"].median()), 4))
        print("worst windows:")
        print(e.sort_values("gap").tail(8)[["uid", "seg", "start", "clip", "tag", "gap", "best_shift"]].round(4).to_string(index=False))
    per = e.groupby("uid").size()
    print("matched windows per participant: min", per.min(), "max", per.max())


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
