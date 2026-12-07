"""The report's example figure (NeurIPS width, 5.5 in), from the frozen results.

    python -m ext.report_example

Writes results/figures/report_example.pdf and .png: for the test clip wav2vec seed 1 decodes best
on hard lineups (averaged over participants), (a) its slow loudness envelope against its three most
similar distractors and three random ones, and (b) the model's six most probable candidates out of
50 in a random and a loudness-matched lineup, for the participant with the median overall F_easy."""
import os
import textwrap

os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

from .make_figures import FONT, R, data, fractions, loadS

plt.rcParams.update({"font.family": FONT, "font.size": 7.2, "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42})


def main():
    d = data()
    S = loadS("w2v", 1)
    fe, fh = fractions(S)
    t = int(np.nanargmax(np.nanmean(fh, axis=0)))
    overall = np.nanmean(fe, axis=1)
    ok = np.flatnonzero(~np.isnan(fe[:, t]))
    p = ok[np.argsort(overall[ok])[len(ok) // 2]]
    i = d["true_ids"][t]
    env = np.load(R + "envelopes.npz")["slow"].astype(float)
    z = (env - env.mean()) / env.std()
    zn = z / (np.linalg.norm(z, axis=1, keepdims=True) + 1e-12)
    sec = np.arange(z.shape[1]) / 120.0
    words = lambda c, n=30: textwrap.shorten(str(d["pool"].clip_words.iloc[c]), n, placeholder="…")

    fig = plt.figure(figsize=(5.5, 3.5))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.15], hspace=0.62, wspace=0.62)
    for col, (group, colr, title) in enumerate(((d["hard"][t][:3], "#0F6E56", "(a) Most loudness-similar distractors"),
                                                (d["easy"][t][:3], "#888780", "Random eligible distractors"))):
        ax = fig.add_subplot(gs[0, col])
        ax.plot(sec, z[i], color="black", lw=1.6, label="heard clip")
        sims = [float(zn[i] @ zn[c]) for c in group]
        for k, c in enumerate(group):
            ax.plot(sec, z[c], color=colr, lw=0.9, alpha=0.95 - 0.2 * k)
        ax.set_title(title + " (cos {})".format(", ".join("{:.2f}".format(v) for v in sims)), fontsize=7, loc="left")
        ax.set_xlabel("Time (s); the word starts at 0.5 s", fontsize=6.8)
        if col == 0:
            ax.set_ylabel("Slow loudness envelope", fontsize=6.8)
        ax.tick_params(labelsize=6.5)
    for col, (kind, others) in enumerate((("(b) Random lineup", d["easy"][t]), ("Loudness-matched lineup", d["hard"][t]))):
        ax = fig.add_subplot(gs[1, col])
        cand = np.r_[i, others][:50]
        s = S[p, t, cand].astype(float)
        prob = np.exp(s - s.max()); prob /= prob.sum()
        order = list(np.argsort(-prob))
        rank = order.index(0) + 1
        top = order[:6] if rank <= 6 else order[:5] + [0]
        ax.barh(range(len(top)), prob[top], color=["#0F6E56" if k == 0 else "#B4B2A9" for k in top])
        ax.set_yticks(range(len(top)))
        ax.set_yticklabels([("#{} ".format(rank) if (k == 0 and rank > 6) else "") + words(cand[k]) for k in top], fontsize=6.2)
        ax.invert_yaxis()
        ax.set_title("{}: heard clip ranked {} of 50".format(kind, rank), fontsize=7, loc="left")
        ax.set_xlabel("Model probability", fontsize=6.8)
        ax.tick_params(axis="x", labelsize=6.5)
    fig.legend(handles=[Patch(color="#0F6E56", label="clip actually heard"), Patch(color="#B4B2A9", label="distractor")],
               frameon=False, loc="upper center", ncol=2, fontsize=6.8, bbox_to_anchor=(0.5, 0.0))
    for ext in ("pdf", "png"):
        fig.savefig(R + "figures/report_example." + ext, dpi=250, bbox_inches="tight")
    print("report_example written: test clip {}, participant {}, heard clip \"{}\"".format(t, int(p), words(i, 60)))


if __name__ == "__main__":
    main()
