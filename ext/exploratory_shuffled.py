
"""Post-freeze, exploratory: where does wav2vec's shuffled control (about 0.54) come from?

For seed 1 of each model, pairs every test window with every non-overlapping test clip j and

measures the fraction of distractors j beats (chance 0.5 in every row):

  model easy / hard  - the model's scores, against all of j's eligible distractors / j's hard lineup

  target easy / hard - the noise-free target-space score G[i, :] in place of the brain estimate,

                       i.e. what the target geometry alone produces

  model vs <split>   - easy, against distractors from one split only"""

import json

from collections import defaultdict



import numpy as np

import pandas as pd



R = "results/"





def beaten(d, x):

    return float(((d < x).mean(-1) + 0.5 * (d == x).mean(-1)).mean())





def main():

    z = np.load(R + "lineups.npz")

    true_ids, hard = z["true_ids"], z["hard"]

    eligible, overlap = np.load(R + "eligible.npy"), np.load(R + "overlap.npy")

    split = pd.read_csv(R + "pool.csv").split.to_numpy()

    out = {}

    for name, seed, gname in (("w2v", 1, "w2v"), ("deepmel", 1, "deepmel"), ("envelope", 1, "envelope")):

        S = np.load(f"{R}S_{name}_s{seed}_own.npy")

        G = np.load(f"{R}G_{gname}.npy").astype(np.float32)

        acc = defaultdict(list)

        for t, i in enumerate(true_ids):

            s = S[:, t, :].astype(np.float32)

            s = s[~np.isnan(s[:, i])]

            if not len(s):

                continue

            g = G[i]

            for u, j in enumerate(true_ids):

                if overlap[i, j]:

                    continue

                D = eligible[j] & ~overlap[i]

                H = hard[u][~overlap[i, hard[u]]]

                acc["model easy"].append(beaten(s[:, D], s[:, [j]]))

                acc["model hard"].append(beaten(s[:, H], s[:, [j]]))

                acc["target easy"].append(beaten(g[D], g[[j]]))

                acc["target hard"].append(beaten(g[H], g[[j]]))

                for sp in ("train", "valid", "test", "gap"):

                    m = D & (split == sp)

                    if m.any():

                        acc[f"model vs {sp}"].append(beaten(s[:, m], s[:, [j]]))

        res = {k: round(float(np.mean(v)), 3) for k, v in acc.items()}

        out[f"{name}_s{seed}"] = res

        print(f"{name} s{seed}: " + "; ".join(f"{k} {v}" for k, v in res.items()))

    json.dump(out, open(R + "exploratory_shuffled.json", "w"), indent=2)





if __name__ == "__main__":

    main()

