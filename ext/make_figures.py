"""More figures for the report, webpage and poster, from the frozen results only.

    python -m ext.make_figures

Writes results/figures/NN_<name>.png (one per figure) and results/figures/README.md, a captioned
index. Each figure is drawn on its own, so one failure does not stop the others; failures are
printed at the end. Hard-coded numbers are the frozen reproduction results (three seeds each,
top-10 over the 190 test segments, from the repo's run_eval_probs)."""
import json
import os
import textwrap
import traceback

os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Patch

R = "results/"
OUT = R + "figures/"
FAM = ("w2v", "deepmel", "envelope")
NAME = {"w2v": "wav2vec", "deepmel": "Deep Mel", "envelope": "Envelope"}
COL = {"w2v": "#1f5fa8", "deepmel": "#c0392b", "envelope": "#7a7a7a"}
RUNS = {"w2v": [("w2v", 1), ("w2v", 2), ("w2v", 3)],
        "deepmel": [("deepmel", 1), ("deepmel2", 2), ("deepmel3", 3)],
        "envelope": [("envelope", 1), ("envelope", 2), ("envelope", 3)]}
SIGS = {"wav2vec": ["4395629c", "ba38d581", "5dcd85a2"], "Deep Mel": ["765c995a", "0a01dee9", "2fe8bdbf"],
        "Envelope": ["613a5eb4", "a73b197d", "260323cb"], "Mel, contrastive": ["04966af2", "5be341d4", "34f042ed"]}
TABLE2 = [("Random", [5.24, 5.25, 5.27], 5.3, 0.1), ("Mel, regression", [5.60, 5.35, 7.31], 6.0, 0.9),
          ("Mel, contrastive", [6.59, 4.79, 6.15], 8.0, 4.8), ("Deep Mel", [24.02, 18.55, 20.91], 24.7, 3.2),
          ("wav2vec 2.0", [27.81, 25.84, 30.84], 25.7, 2.9)]
TABLE3 = [("Full model", [27.81, 25.84, 30.84], 25.7, 2.9), ("Spatial attention dropout", [27.20, 27.02, 30.42], 26.8, 0.7),
          ("GELU replaced by ReLU", [27.02, 26.05, 25.89], 24.6, 2.1), ("Skip connections", [25.94, 23.51, 26.18], 24.2, 2.7),
          ("Subject layer", [21.90, 18.12, 21.77], 20.2, 1.3), ("Final convolutions", [17.69, 20.19, 22.41], 19.0, 4.4),
          ("Clamping", [25.62, 15.74, 18.52], 14.1, 1.0), ("Initial 1x1 convolution", [20.13, 18.34, 20.18], 22.1, 1.9),
          ("Spatial attention", [15.91, 20.49, 21.92], 20.6, 2.2), ("Non-residual GLU convolution", [5.55, 6.59, 6.15], 6.0, 0.2)]
AIM1 = [("wav2vec target,\nregression loss", [5.25, 5.27, 5.27]), ("Mel target,\nregression loss", [5.60, 5.35, 7.31]),
        ("Mel target,\ncontrastive", [6.59, 4.79, 6.15]), ("Envelope target,\ncontrastive", [11.33, 12.24, 8.60]),
        ("Deep Mel target,\ncontrastive", [24.02, 18.55, 20.91]), ("wav2vec target,\ncontrastive", [27.81, 25.84, 30.84]),
        ("wav2vec, no\nsubject layer", [21.90, 18.12, 21.77])]
CAPTIONS = {}

_have = {f.name for f in font_manager.fontManager.ttflist}
FONT = next((f for f in ("Liberation Sans", "Arial", "Helvetica") if f in _have), "DejaVu Sans")
FS = 1.0 if FONT != "DejaVu Sans" else 0.9
plt.rcParams.update({"font.family": FONT, "font.size": 10, "axes.spines.top": False, "axes.spines.right": False})


def save(fig, name, caption):
    fig.savefig(OUT + name, dpi=200, bbox_inches="tight")
    plt.close(fig)
    CAPTIONS[name] = caption
    print("wrote", name, flush=True)


def jload(path):
    return json.load(open(R + path))


_cache = {}


def data():
    if not _cache:
        z = np.load(R + "lineups.npz")
        _cache.update(true_ids=z["true_ids"], hard=z["hard"], band=z["band"], easy=z["easy"],
                      eligible=np.load(R + "eligible.npy"), pool=pd.read_csv(R + "pool.csv"))
    return _cache


def fractions(S):
    """Per-window F on easy (all eligible) and hard lineups, [P, T], same definition as the read-out."""
    d = data()
    P, T = S.shape[0], len(d["true_ids"])
    fe, fh = np.full((P, T), np.nan), np.full((P, T), np.nan)
    for t, i in enumerate(d["true_ids"]):
        s = S[:, t, :].astype(np.float32)
        x = s[:, [i]]
        ok = ~np.isnan(x[:, 0])
        for out, idx in ((fe, np.flatnonzero(d["eligible"][i])), (fh, d["hard"][t])):
            c = s[:, idx]
            out[ok, t] = ((c < x).mean(1) + 0.5 * (c == x).mean(1))[ok]
    return fe, fh


def top10_paper(S):
    """Paper-style top-10 per participant: rank among the test clips only."""
    d = data()
    ids = d["true_ids"]
    P, T = S.shape[0], len(ids)
    hit = np.full((P, T), np.nan)
    for t in range(T):
        s = S[:, t, ids].astype(np.float32)
        ok = ~np.isnan(s[:, t])
        hit[ok, t] = ((s[ok] > s[ok, t:t + 1]).sum(1) < 10).astype(float)
    return np.nanmean(hit, axis=1)


def loadS(name, seed, cond="own"):
    return np.load("{}S_{}_s{}_{}.npy".format(R, name, seed, cond))


# ---------- methods ----------

def fig_framework():
    BLUE = dict(fill="#E6F1FB", edge="#185FA5", title="#0C447C", text="#0C447C")
    TEAL = dict(fill="#E1F5EE", edge="#0F6E56", title="#085041", text="#04342C")
    AMBER = dict(fill="#FAEEDA", edge="#854F0B", title="#633806", text="#412402")
    fig = plt.figure(figsize=(16, 10.4))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 160); ax.set_ylim(0, 104); ax.axis("off")

    def rbox(x0, y0, x1, y1, fill, edge, lw=1.2, r=0.8, ls="-", z=1):
        ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle="round,pad=0,rounding_size={}".format(r),
                                    fc=fill, ec=edge, lw=lw, ls=ls, zorder=z))

    def node(x0, y0, x1, y1, title, sub, pal, ts=11, ss=9.2):
        rbox(x0, y0, x1, y1, "white", pal["edge"], lw=1.0, z=3)
        cx, n = (x0 + x1) / 2, len(sub)
        top = (y0 + y1) / 2 + (1.9 + n * 1.65) / 2
        ax.text(cx, top - 0.9, title, ha="center", va="center", fontsize=ts * FS, weight="bold", color=pal["title"], zorder=4)
        for k, s in enumerate(sub):
            ax.text(cx, top - 2.35 - k * 1.65, s, ha="center", va="center", fontsize=ss * FS, color=pal["text"], zorder=4)

    def arrow(x0, y0, x1, y1, color="#444441", lw=1.3):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=13, color=color, lw=lw, zorder=5, shrinkA=0, shrinkB=0))

    def band(x0, y0, x1, y1, label, pal):
        rbox(x0, y0, x1, y1, pal["fill"], pal["edge"], lw=1.4, r=1.5, z=0)
        ax.text(x0 + 1.5, y1 - 1.7, label, ha="left", va="center", fontsize=13 * FS, weight="bold", color=pal["title"], zorder=2)

    def bullets(x, y, items, pal, size=9.6, width=60, gap=1.62):
        for it in items:
            if it.startswith("#"):
                y -= 0.5
                ax.text(x, y, it[1:], ha="left", va="center", fontsize=(size + 0.6) * FS, weight="bold", color=pal["title"], zorder=4)
                y -= gap + 0.15
                continue
            for j, line in enumerate(textwrap.wrap(it, width)):
                ax.text(x + (0 if j == 0 else 1.3), y, ("• " if j == 0 else "") + line, ha="left", va="center", fontsize=size * FS, color=pal["text"], zorder=4)
                y -= gap

    ax.text(80, 101.6, "Decoding perceived speech from EEG: the original framework and our project", ha="center", va="center", fontsize=18 * FS, weight="bold", color="#2C2C2A")
    ax.text(80, 99.0, "Défossez et al. (2023), reproduced and extended on the Brennan & Hale (2019) EEG dataset  ·  CS 7150 Deep Learning  ·  Hasita Meka and Ardhra Ann Denny", ha="center", va="center", fontsize=10.5 * FS, color="#5F5E5A")
    band(2, 56.5, 158, 96.5, "A   Original framework (Défossez et al., 2023): contrastive decoding of perceived speech", BLUE)
    node(4, 81, 24, 91, "Speech audio", ["3 s window heard"], BLUE)
    node(29, 81, 63, 91, "wav2vec 2.0", ["pretrained on 56k hours, frozen", "average of last 4 layers"], BLUE)
    node(68, 81, 92, 91, "Speech features Y", ["F × T"], BLUE)
    node(116, 81, 156, 91, "CLIP contrastive loss", ["match Z to its own Y,", "other batch clips as negatives"], BLUE)
    node(4, 64, 24, 76, "EEG recording X", ["60 sensors × 3 s", "resampled to 120 Hz"], BLUE)
    node(27.5, 63.5, 46.5, 76.5, "Preprocessing", ["baseline, robust scaler,", "clamp at 20 SD,", "150 ms stimulus shift"], BLUE, ss=8.6)
    rbox(49, 62.5, 113, 78.2, "#F4F9FE", BLUE["edge"], lw=1.0, ls="--", z=2)
    ax.text(81, 77.0, "Brain module (one network for all participants)", ha="center", va="center", fontsize=10 * FS, weight="bold", color=BLUE["title"], zorder=4)
    for x0, x1, t, s in [(50, 61.5, "Spatial attention", ["270 channels from", "sensor positions;", "spatial dropout"]),
                         (62.5, 74, "1×1 conv", ["mixes channels"]), (75, 86.5, "Subject layer", ["one matrix per", "participant"]),
                         (87.5, 99.5, "5 conv blocks", ["residual, dilated;", "GELU, BatchNorm,", "GLU"]),
                         (100.5, 112, "Final convs", ["two 1×1 convs", "to F channels"])]:
        node(x0, 63.5, x1, 75.2, t, s, BLUE, ts=9.4, ss=8.2)
    node(116, 64, 135, 76, "Brain features Z", ["F × T"], BLUE)
    node(138, 62.5, 156, 77.5, "Zero-shot test", ["rank ~190 test clips", "by the score Z · Y;", "top-1 and top-10;", "Brennan: 25.7% top-10"], BLUE, ss=8.6)
    for a in [(24, 86, 29, 86), (63, 86, 68, 86), (92, 86, 116, 86), (24, 70, 27.5, 70), (46.5, 70, 49, 70), (113, 70, 116, 70), (135, 70, 138, 70), (125.5, 76, 125.5, 81)]:
        arrow(*a)
    for a, b in [(61.5, 62.5), (74, 75), (86.5, 87.5), (99.5, 100.5)]:
        arrow(a, 69.3, b, 69.3, lw=1.0)
    ax.text(4, 60.3, "Paper's comparisons: regression vs contrastive loss; mel spectrogram, Deep Mel (learned end to end) or wav2vec 2.0 targets (Table 2); nine architecture ablations (Table 3).", ha="left", va="center", fontsize=9.6 * FS, color=BLUE["text"], zorder=4)
    ax.text(4, 58.5, "Paper's claims: the contrastive loss, the pretrained speech representation and the cross-participant subject layer drive accuracy; the decoder relies on lexical and contextual semantics.", ha="left", va="center", fontsize=9.6 * FS, color=BLUE["text"], zorder=4)
    band(2, 22, 158, 51.5, "B   Our work on Brennan EEG: 33 participants, authors' code on Northeastern's Explorer cluster, one V100, three seeds", TEAL)
    for x0, x1 in [(4, 54), (55.5, 105.5), (107, 156)]:
        rbox(x0, 23.5, x1, 48.2, "white", TEAL["edge"], lw=1.0, z=1)
    bullets(5.5, 46.6, ["#1  Reproduction: the paper's Brennan results", "48 trainings; 42 reproduce Tables 2 and 3",
                        "Table 2: random 5.25%, mel regression 6.1%, mel contrastive 5.8%, Deep Mel 21.2%, wav2vec 28.2 ± 2.5% top-10 (paper 25.7%)",
                        "Table 3: 9 of 10 ablation rows match; removing the GLU conv collapses decoding to chance (6.1%)",
                        "Subject layer, spatial attention, first or final convs: −7.6 to −8.7 points each",
                        "Exception: without clamping 20.0 ± 5.1% (paper 14.1 ± 1.0%)",
                        "Setup: Adam 3e-4, batch 256 on one GPU (paper 2 × 128), early stopping; 26,283 / 6,154 / 6,265 examples"], TEAL)
    bullets(57, 46.6, ["#2  Aim 1: why does the framework work?", "Contrastive loss: wav2vec trained with regression → 5.26%, exactly chance",
                       "Speech target: loudness envelope 10.7% < Deep Mel 21.2% < wav2vec 28.2%", "Subject layer: training without it → 20.6%",
                       "Probe, swap subject layers: own 28.9% → average layer 21.1% → another participant's 15.9% top-10",
                       "Probe, remove a scalp region from attention: drops ≤ 0.011 in F_easy, inside the range of 20 random patches",
                       "Reading: the subject layer is participant-specific; no single scalp region carries the decoding (eye or muscle signals not ruled out)"], TEAL)
    ax.text(108.5, 46.1, "3  Aim 2: loudness-matched lineups", ha="left", va="center", fontsize=10.2 * FS, weight="bold", color=TEAL["title"], zorder=4)
    node(108.5, 37.3, 130.5, 43.6, "2,040 clips", ["one per word, 3 s"], TEAL, ts=9.6, ss=8.4)
    node(133, 37.3, 154.5, 43.6, "Loudness envelopes", ["log power, 8 Hz"], TEAL, ts=9.6, ss=8.4)
    node(108.5, 30.2, 130.5, 36.0, "Easy lineup", ["all eligible clips"], TEAL, ts=9.6, ss=8.4)
    node(133, 30.2, 154.5, 36.0, "Hard lineup", ["49 most loudness-similar"], TEAL, ts=9.6, ss=8.4)
    arrow(130.5, 40.4, 133, 40.4, lw=1.0); arrow(143.7, 37.3, 143.7, 36.0, lw=1.0); arrow(119.5, 37.3, 119.5, 36.0, lw=1.0)
    for y, t in [(28.2, "Score with trained wav2vec, Deep Mel, envelope (× 3 seeds)"), (26.6, "Retention R = (F_hard − 0.5) / (F_easy − 0.5); reference readers → p"),
                 (25.0, "Committed rule: p < 0.33 loudness · 0.33–0.67 mixed · > 0.67 beyond")]:
        ax.text(108.5, y, "• " + t, ha="left", va="center", fontsize=9.3 * FS, color=TEAL["text"], zorder=4)
    for x, lab in [(29, "same code and configurations"), (80.5, "trained models ablated and probed"), (131.5, "trained models scored on new lineups")]:
        arrow(x, 56.5, x, 51.5, color=TEAL["edge"], lw=1.6)
        ax.text(x + 1.2, 54.0, lab, ha="left", va="center", fontsize=9.4 * FS, style="italic", color=TEAL["title"])
    band(2, 1.5, 158, 17.5, "C   Results and outputs", AMBER)
    for x0, x1 in [(4, 78), (80, 118), (120, 156)]:
        rbox(x0, 3, x1, 14.6, "white", AMBER["edge"], lw=1.0, z=1)
    bullets(5.5, 13.2, ["#Aim 2 results (three seeds pooled)", "Retention R: wav2vec 0.76 · Deep Mel 0.59 · envelope 0.27",
                        "Position p: wav2vec 0.34 [0.20, 0.46], between loudness-driven and mixed; Deep Mel −0.25, loudness-driven",
                        "50-clip top-10, random → matched: 58 → 46% · 45 → 32% · 30 → 18% (chance 20%)",
                        "Envelope check of the reference readers failed, so zone labels are unvalidated"], AMBER, width=96, gap=1.5)
    bullets(81.5, 13.2, ["#Conclusion", "A substantial part of what all three decoders use is lost when loudness is matched",
                         "wav2vec loses least; what it keeps beyond loudness is not identified", "Shuffled-control offset leaves R unchanged"], AMBER, width=50, gap=1.5)
    bullets(121.5, 13.2, ["#Outputs", "Frozen, tagged results (predictions-v1, results-frozen, probes-frozen)",
                          "8-page report, interactive demo, webpage and poster", "Code: course repo and fork"], AMBER, width=44, gap=1.5)
    for x in (29, 80.5, 131.5):
        arrow(x, 22, x, 17.5, color=AMBER["edge"], lw=1.6)
    fig.savefig(OUT + "01_framework.pdf")
    save(fig, "01_framework.png", "The whole project on one page: the paper's framework (A), our reproduction, Aim 1 and Aim 2 (B), and the results and outputs (C). A PDF version is alongside for printing.")


def example_clip():
    """The test clip whose hard lineup wav2vec seed 1 decodes best on average, for the worked examples."""
    if "example" not in _cache:
        fe, fh = fractions(loadS("w2v", 1))
        _cache["fh_w2v1"] = fh
        _cache["example"] = int(np.nanargmax(np.nanmean(fh, axis=0)))
    return _cache["example"]


def fig_lineup_construction():
    d = data()
    env = np.load(R + "envelopes.npz")["slow"].astype(float)
    z = (env - env.mean()) / env.std()
    zn = z / (np.linalg.norm(z, axis=1, keepdims=True) + 1e-12)
    t = example_clip()
    i = d["true_ids"][t]
    hard3, easy3 = d["hard"][t][:3], d["easy"][t][:3]
    sec = np.arange(z.shape[1]) / 120.0
    words = lambda c: textwrap.shorten(str(d["pool"].clip_words.iloc[c]), 34, placeholder="…")
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.6), sharey=True)
    for ax, group, col, title in ((axes[0], hard3, "#0F6E56", "Hard lineup: the most loudness-similar distractors"),
                                  (axes[1], easy3, "#888780", "Easy lineup: random eligible distractors")):
        ax.plot(sec, z[i], color="black", lw=2.2, label="heard: \u201c{}\u201d".format(words(i)))
        for k, c in enumerate(group):
            ax.plot(sec, z[c], color=col, lw=1.2, alpha=0.9 - 0.2 * k,
                    label="cos {:.2f}: \u201c{}\u201d".format(float(zn[i] @ zn[c]), words(c)))
        ax.set_title(title, fontsize=10.5, loc="left")
        ax.set_xlabel("Time from clip start (s); the word starts at 0.5 s")
        ax.legend(frameon=False, fontsize=7.8, loc="upper left", bbox_to_anchor=(0, -0.22), ncol=1)
    axes[0].set_ylabel("Slow loudness envelope (standardized)")
    save(fig, "02_lineup_construction.png", "How a lineup is built, for one test clip. Every clip's loudness envelope (log broadband power, low-passed at 8 Hz) is compared by cosine similarity; the hard lineup takes the 49 most similar eligible clips (left, top 3 shown), the easy lineup uses all eligible clips (right, 3 random ones shown).")


def fig_similarity():
    d = data()
    env = np.load(R + "envelopes.npz")["slow"].astype(float)
    z = (env - env.mean()) / env.std()
    z = z / (np.linalg.norm(z, axis=1, keepdims=True) + 1e-12)
    sim = z @ z.T
    allv = np.concatenate([sim[i, d["eligible"][i]] for i in d["true_ids"]])
    hardv = np.concatenate([sim[i, d["hard"][t]] for t, i in enumerate(d["true_ids"])])
    fig, ax = plt.subplots(figsize=(7, 3.6))
    bins = np.linspace(-1, 1, 81)
    ax.hist(allv, bins=bins, density=True, color="#B4B2A9", label="all eligible distractors (median {:.2f})".format(np.median(allv)))
    ax.hist(hardv, bins=bins, density=True, color="#0F6E56", alpha=0.75, label="hard lineups (median {:.2f})".format(np.median(hardv)))
    ax.set_xlabel("Cosine similarity of slow loudness envelopes to the heard clip")
    ax.set_ylabel("Density")
    ax.legend(frameon=False, fontsize=9)
    save(fig, "03_similarity_distributions.png", "Hard lineups really are loudness-matched: similarity of each distractor's slow envelope to the heard clip, over all 181 test clips, for all eligible distractors and for the 49 in each hard lineup.")


def anchor_curve(name):
    z = np.load("{}anchors_{}.npz".format(R, name))
    fe, fh = np.nanmean(z["f_easy"], axis=1), np.nanmean(z["f_hard"], axis=1)
    ok = fe > 0.53
    return fe[ok], (fh[ok] - 0.5) / (fe[ok] - 0.5)


def fig_reference_readers():
    ro = {f: jload("readout_{}.json".format(f)) for f in FAM}
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    for name, lab, style in (("loud", "loudness reader, slow envelope (committed)", dict(color="black", lw=2)),
                             ("loud_raw", "loudness reader, raw envelope", dict(color="black", lw=1.2, ls="--")),
                             ("envelope", "reader of the envelope model's own targets", dict(color="#7a7a7a", lw=1.2, ls=":")),
                             ("w2v", "whole-target reader, wav2vec space", dict(color=COL["w2v"], lw=1.6)),
                             ("deepmel", "whole-target reader, Deep Mel space (seed 1)", dict(color=COL["deepmel"], lw=1.6))):
        if os.path.exists("{}anchors_{}.npz".format(R, name)):
            x, y = anchor_curve(name)
            ax.plot(x, y, label=lab, **style)
    for f in FAM:
        fe, r = ro[f]["F_easy"], ro[f]["R"]
        ax.errorbar(fe[0], r[0], xerr=[[fe[0] - fe[1]], [fe[2] - fe[0]]], yerr=[[r[0] - r[1]], [r[2] - r[0]]],
                    fmt="o", ms=8, color=COL[f], capsize=3, label="{} model (pooled)".format(NAME[f]))
    ax.set_xlabel("F_easy (share of distractors beaten, all eligible)")
    ax.set_ylabel("Retention R on hard lineups")
    ax.set_xlim(0.53, 1.0); ax.set_ylim(-0.1, 1.05)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    save(fig, "04_reference_readers.png", "The reference readers behind p. Each curve is a simulated reader (true target plus Gaussian noise) at increasing accuracy; the model's p is its position between the loudness reader and its own whole-target reader at its own F_easy. The envelope model falls far below every loudness reader, which is why the readers are not validated.")


# ---------- reproduction ----------

def fig_table2():
    fig, ax = plt.subplots(figsize=(8, 3.8))
    x = np.arange(len(TABLE2)); w = 0.36
    for k, (lab, seeds, pm, psd) in enumerate(TABLE2):
        ax.bar(k - w / 2, np.mean(seeds), w, yerr=np.std(seeds, ddof=1), color="#1f5fa8", capsize=3, label="ours (3 seeds)" if k == 0 else None)
        ax.plot([k - w / 2] * 3, seeds, "k.", ms=4)
        ax.bar(k + w / 2, pm, w, yerr=psd, color="#B4B2A9", capsize=3, label="paper" if k == 0 else None)
    ax.axhline(100 * 10 / 190, color="black", ls="--", lw=0.8)
    ax.text(-0.45, 6.2, "chance 5.26%", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels([t[0] for t in TABLE2])
    ax.set_ylabel("Top-10 accuracy (%)")
    ax.legend(frameon=False)
    save(fig, "05_reproduction_table2.png", "Reproduction of the paper's Table 2 (Brennan column): top-10 accuracy over 190 test segments, our three seeds (mean ± SD, dots) against the paper (mean ± SD).")


def fig_table3():
    fig, ax = plt.subplots(figsize=(8, 4.6))
    for k, (lab, seeds, pm, pse) in enumerate(TABLE3):
        ax.errorbar(np.mean(seeds), k - 0.15, xerr=np.std(seeds, ddof=1), fmt="o", color="#1f5fa8", capsize=3, label="ours (mean ± SD)" if k == 0 else None)
        ax.plot(seeds, [k - 0.15] * 3, ".", color="#1f5fa8", alpha=0.5, ms=4)
        ax.errorbar(pm, k + 0.15, xerr=pse, fmt="s", color="#5F5E5A", capsize=3, label="paper (mean ± SEM)" if k == 0 else None)
    ax.set_yticks(range(len(TABLE3))); ax.set_yticklabels([("Without: " if k else "") + t[0] for k, t in enumerate(TABLE3)])
    ax.invert_yaxis()
    ax.axvline(100 * 10 / 190, color="black", ls="--", lw=0.8)
    ax.set_xlabel("Top-10 accuracy (%)")
    ax.legend(frameon=False, loc="lower right")
    save(fig, "06_reproduction_table3.png", "Reproduction of the paper's Table 3 (Brennan column): top-10 accuracy without each component. Nine of ten rows match; removing clamping costs less and varies more in ours.")


def history(sig):
    for base in ("cluster/xps/", "outputs/xps/"):
        p = base + sig + "/history.json"
        if os.path.exists(p):
            return json.load(open(p))
    return None


def series(h, split):
    out = []
    for e in h:
        v = e.get(split, {}) if isinstance(e, dict) else {}
        out.append(v.get("loss", np.nan) if isinstance(v, dict) else np.nan)
    return np.asarray(out, float)


def fig_training_curves():
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.4), sharey=True)
    found = 0
    for ax, (lab, sigs) in zip(axes, SIGS.items()):
        for k, sig in enumerate(sigs):
            h = history(sig)
            if not h:
                continue
            found += 1
            tr, va = series(h, "train"), series(h, "valid")
            ep = np.arange(1, len(h) + 1)
            ax.plot(ep, tr, color="#888780", lw=1, alpha=0.8, label="train" if k == 0 else None)
            ax.plot(ep, va, color="#1f5fa8", lw=1.4, alpha=0.6 + 0.2 * k, label="validation" if k == 0 else None)
            if np.isfinite(va).any():
                b = int(np.nanargmin(va))
                ax.plot(ep[b], va[b], "o", color="#1f5fa8", ms=4)
        ax.set_title(lab + " (3 seeds)", fontsize=10, loc="left")
        ax.set_xlabel("Epoch (1,200 updates)")
    axes[0].set_ylabel("Contrastive loss")
    axes[0].legend(frameon=False, fontsize=8)
    if not found:
        plt.close(fig)
        raise RuntimeError("no history.json found under cluster/xps or outputs/xps")
    h = history(SIGS["wav2vec"][0])
    if h and not np.isfinite(series(h, "valid")).any():
        plt.close(fig)
        first = h[0] if isinstance(h, list) and h else h
        raise RuntimeError("no train/valid loss in history.json; first entry: " + str(first)[:300])
    save(fig, "07_training_curves.png", "Training curves of the contrastive models: training and validation loss per epoch for three seeds each; dots mark the best validation epoch, the checkpoint kept (early stopping after 10 epochs without improvement).")


# ---------- Aim 1 ----------

def fig_aim1_ingredients():
    fig, ax = plt.subplots(figsize=(10, 3.9))
    cols = ["#B4B2A9", "#B4B2A9", "#888780", "#7a7a7a", "#c0392b", "#1f5fa8", "#85B7EB"]
    for k, ((lab, seeds), c) in enumerate(zip(AIM1, cols)):
        ax.bar(k, np.mean(seeds), 0.6, yerr=np.std(seeds, ddof=1), color=c, capsize=3)
        ax.plot([k] * 3, seeds, "k.", ms=4)
        ax.text(k, np.mean(seeds) + np.std(seeds, ddof=1) + 0.8, "{:.1f}%".format(np.mean(seeds)), ha="center", fontsize=8.5)
    ax.axhline(100 * 10 / 190, color="black", ls="--", lw=0.8)
    ax.text(6.45, 6.2, "chance", fontsize=8, ha="right")
    ax.set_xticks(range(len(AIM1))); ax.set_xticklabels([a[0] for a in AIM1], fontsize=8.5)
    ax.set_ylabel("Top-10 accuracy (%)")
    save(fig, "08_aim1_ingredients.png", "Aim 1, the three credited ingredients on Brennan: without the contrastive loss decoding is at chance; richer speech targets decode better (envelope < Deep Mel < wav2vec); removing the subject layer costs 7.6 points. Bars: mean ± SD over three seeds (dots).")


def fig_probes():
    P = jload("probes.json")
    rows = [("Another participant's subject layer", "donor (5 shuffles)", "#1f5fa8"), ("Average subject layer", "mean layer", "#1f5fa8")]
    rows += [("{} removed ({} sensors)".format(c[3:].replace("_", " ").capitalize(), P[c].get("sensors_removed", "?")), c, "#c0392b")
             for c in P if c.startswith("no_")]
    patches = [P[c]["drop_F_easy"][0] for c in P if c.startswith("random_patch")]
    fig, ax = plt.subplots(figsize=(8.5, 3.8))
    for k, (lab, key, col) in enumerate(rows):
        d, lo, hi = P[key]["drop_F_easy"]
        ax.errorbar(d, k, xerr=[[d - lo], [hi - d]], fmt="o", color=col, capsize=3, ms=6)
        ax.text(0.141, k, "{:.1f}%".format(100 * P[key]["top10_paper"]), va="center", ha="right", fontsize=8.5)
    ax.scatter(patches, [len(rows)] * len(patches), color="#888780", s=16, zorder=3)
    ax.text(0.141, -0.9, "top-10", va="center", ha="right", fontsize=8.5, style="italic")
    ax.axvline(0, color="black", lw=0.8)
    ax.set_yticks(range(len(rows) + 1)); ax.set_yticklabels([r[0] for r in rows] + ["20 random patches (each dot)"])
    ax.set_ylim(len(rows) + 0.6, -1.4); ax.set_xlim(-0.01, 0.142)
    ax.set_xlabel("Drop in F_easy from the model's own scores (wav2vec seed 1, own top-10 {:.1f}%)".format(100 * P["own"]["top10_paper"]))
    save(fig, "09_probes.png", "Aim 1 probes on the trained wav2vec model (seed 1), at test time only: replacing each participant's subject layer costs far more than removing any scalp region from the spatial attention, and no region costs more than random patches of the same size. Intervals: two-way bootstrap 95%.")


def fig_scalp_regions():
    lay = np.load(R + "sensor_layout.npz")
    C = jload("probe_conditions.json")
    pos, names, valid, w = lay["positions"], lay["names"], lay["valid"].astype(bool), lay["weights"]
    fig, ax = plt.subplots(figsize=(6.4, 6.4))
    sc = ax.scatter(pos[valid, 0], pos[valid, 1], c=w[valid], cmap="Reds", s=90, edgecolors="#444441", linewidths=0.5, zorder=3)
    for n, p, ok in zip(names, pos, valid):
        if ok:
            ax.text(p[0], p[1] - 0.035, str(n), ha="center", va="top", fontsize=6.5, color="#444441", zorder=4)
    ring = ["#185FA5", "#0F6E56", "#854F0B", "#993556", "#534AB7"]
    handles = []
    for c, v in C.items():
        ctr = v["center"]
        if c.startswith("no_"):
            col = ring[len(handles) % len(ring)]
            ax.add_patch(Circle(ctr, 0.2, fill=False, ec=col, lw=1.6, ls=["-", "--", "-.", ":", "-"][len(handles) % 5], zorder=2))
            handles.append(Line2D([], [], color=col, lw=1.6, ls=["-", "--", "-.", ":", "-"][len(handles) % 5],
                                  label="{} ({} sensors)".format(c[3:].replace("_", " "), v.get("sensors_removed", "?"))))
        else:
            ax.plot(ctr[0], ctr[1], "x", color="#888780", ms=6, zorder=2)
    ax.set_xlim(-0.3, 1.3); ax.set_ylim(-0.3, 1.32); ax.set_aspect("equal"); ax.axis("off")
    ax.text(0.5, 1.30, "front of the head", ha="center", fontsize=8.5, color="#5F5E5A")
    cb = fig.colorbar(sc, ax=ax, shrink=0.6, pad=0.02)
    cb.set_label("Mean spatial attention weight")
    handles.append(Line2D([], [], marker="x", color="#888780", ls="", label="random patch centre"))
    ax.legend(handles=handles, frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.0), ncol=3)
    save(fig, "10_scalp_regions.png", "The 60 EEG sensors in the attention module's own layout, coloured by the trained model's mean spatial attention weight, with the five regions removed in the probe and the centres of the 20 random patches.")


# ---------- Aim 2 ----------

def per_participant():
    if "pp" not in _cache:
        out = {}
        for f in FAM:
            fes, fhs, tops = [], [], []
            for name, seed in RUNS[f]:
                S = loadS(name, seed)
                fe, fh = fractions(S)
                fes.append(np.nanmean(fe, 1)); fhs.append(np.nanmean(fh, 1)); tops.append(top10_paper(S))
            out[f] = (np.mean(fes, 0), np.mean(fhs, 0), np.mean(tops, 0))
        _cache["pp"] = out
    return _cache["pp"]


def fig_per_participant_accuracy():
    pp = per_participant()
    rng = np.random.default_rng(0)
    fig, ax = plt.subplots(figsize=(7, 3.8))
    for k, f in enumerate(FAM):
        v = 100 * pp[f][2]
        ax.scatter(k + rng.uniform(-0.18, 0.18, len(v)), v, color=COL[f], s=18, alpha=0.8)
        ax.plot([k - 0.28, k + 0.28], [np.median(v)] * 2, color="black", lw=1.5)
        ax.text(k + 0.32, np.median(v), "median {:.1f}%".format(np.median(v)), va="center", fontsize=8)
    ax.axhline(100 * 10 / 181, color="black", ls="--", lw=0.8)
    ax.text(-0.45, 100 * 10 / 181 + 0.8, "chance", fontsize=8)
    ax.set_xticks(range(3)); ax.set_xticklabels([NAME[f] for f in FAM])
    ax.set_ylabel("Top-10 accuracy (%)"); ax.set_xlim(-0.5, 2.9)
    save(fig, "11_per_participant_accuracy.png", "Paper-style top-10 accuracy for each of the 33 participants (ranking among the 181 test clips), averaged over three seeds; lines mark the medians.")


def fig_per_participant_easy_hard():
    pp = per_participant()
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharex=True, sharey=True)
    for ax, f in zip(axes, FAM):
        fe, fh, _ = pp[f]
        ax.scatter(fe, fh, color=COL[f], s=20, alpha=0.85)
        ax.plot([0.4, 1], [0.4, 1], color="#888780", lw=0.8, ls="--")
        ax.axhline(0.5, color="black", lw=0.6, ls=":"); ax.axvline(0.5, color="black", lw=0.6, ls=":")
        ax.set_title(NAME[f], loc="left", fontsize=10.5)
        ax.set_xlabel("F_easy (all eligible distractors)")
        ax.set_xlim(0.4, 0.95); ax.set_ylim(0.4, 0.95)
    axes[0].set_ylabel("F_hard (49 loudness-matched)")
    save(fig, "12_per_participant_easy_hard.png", "Every participant loses accuracy on loudness-matched lineups: each dot is one participant's F on easy (x) against hard (y) lineups, averaged over three seeds. The dashed line is no loss; dotted lines mark chance.")


def fig_p_forest():
    ro = {f: jload("readout_{}.json".format(f)) for f in ("w2v", "deepmel")}
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.axvspan(-1.4, 0.33, color="#F1EFE8"); ax.axvspan(0.67, 1.4, color="#E6F1FB")
    for xz in (0.33, 0.67):
        ax.axvline(xz, color="black", ls=":", lw=0.8)
    y, ticks = 0, []
    for f in ("w2v", "deepmel"):
        for (name, seed), r in zip(RUNS[f], [jload("report_{}_s{}.json".format(n, s)) for n, s in RUNS[f]]):
            p, (lo, hi) = r["p"], r["p_ci95"]
            ax.errorbar(p, y, xerr=[[p - lo], [hi - p]], fmt="o", color=COL[f], capsize=3, ms=5, alpha=0.75)
            ticks.append("{} seed {}".format(NAME[f], seed)); y += 1
        v = ro[f]["p"]
        ax.errorbar(v[0], y, xerr=[[v[0] - v[1]], [v[2] - v[0]]], fmt="D", color=COL[f], capsize=4, ms=7)
        ticks.append("{}, pooled".format(NAME[f])); y += 1.5
    ax.set_yticks([0, 1, 2, 3, 4.5, 5.5, 6.5, 7.5]); ax.set_yticklabels(ticks); ax.invert_yaxis()
    for xt, t in ((-0.55, "loudness-driven"), (0.5, "mixed"), (1.03, "beyond loudness")):
        ax.text(xt, -0.9, t, ha="center", fontsize=8.5)
    ax.set_xlim(-1.4, 1.4)
    ax.set_xlabel("Position p (0 = loudness reader, 1 = whole-target reader)")
    save(fig, "13_position_p_forest.png", "Position p with 95% intervals, per seed and pooled, against the committed zones. Seeds vary a lot; the pooled wav2vec interval spans the loudness-driven and mixed zones, Deep Mel's lies in the loudness-driven zone. The zones rest on reference readers that failed their check.")


def fig_anchor_check():
    ac = jload("diagnostics.json")["anchor_check"]
    lab = {"loud": "Slow envelope (committed)", "loud_raw": "Raw envelope", "envelope": "Envelope model's own targets"}
    fig, ax = plt.subplots(figsize=(7.5, 3.0))
    for k, (key, v) in enumerate(ac.items()):
        a, (alo, ahi) = v["R_anchor"], v["R_anchor_ci"]
        ax.errorbar(a, k, xerr=[[a - alo], [ahi - a]], fmt="v", color="black", capsize=3, ms=7, label="loudness reader" if k == 0 else None)
        r, (rlo, rhi) = v["R"], v["R_ci"]
        ax.errorbar(r, k + 0.2, xerr=[[r - rlo], [rhi - r]], fmt="o", color=COL["envelope"], capsize=3, ms=7, label="envelope model" if k == 0 else None)
    ax.set_yticks(range(len(ac))); ax.set_yticklabels([lab.get(k, k) for k in ac]); ax.invert_yaxis()
    ax.set_xlabel("Retention R on hard lineups (95% CI)")
    ax.legend(frameon=False, fontsize=8.5, loc="upper center", bbox_to_anchor=(0.5, -0.28), ncol=2)
    save(fig, "14_anchor_check.png", "The committed validation check: a trained envelope decoder should retain as much as a simulated loudness reader of the same accuracy. It retains far less in every loudness space tested, so the simulated readers are too forgiving.")


def fig_shuffled():
    ex = jload("exploratory_shuffled.json")
    keys = [("model vs train", "training clips"), ("model vs valid", "validation clips"), ("model vs gap", "boundary clips"),
            ("model vs test", "other test clips"), ("model hard", "hard lineup"), ("target easy", "targets alone")]
    fig, ax = plt.subplots(figsize=(9, 3.6))
    w = 0.26
    for j, f in enumerate(FAM):
        v = ex.get(f + "_s1", {})
        ax.bar(np.arange(len(keys)) + (j - 1) * w, [v.get(k, np.nan) for k, _ in keys], w, color=COL[f], label=NAME[f])
    ax.axhline(0.5, color="black", lw=0.8, ls="--")
    ax.set_xticks(range(len(keys))); ax.set_xticklabels([k[1] for k in keys])
    ax.set_ylim(0.4, 0.8); ax.set_ylabel("F of an unrelated test clip")
    ax.legend(frameon=False, fontsize=8.5)
    save(fig, "15_shuffled_control.png", "Post-freeze check of the shuffled control (seed 1): an unrelated test clip should beat half of the distractors. For wav2vec it beats more of the non-test clips but exactly half of the other test clips, and its targets alone show the same clustering; retention is barely affected.")


def fig_example_lineups():
    d = data()
    S = loadS("w2v", 1)
    t = example_clip()
    fh = _cache["fh_w2v1"][:, t]
    order = np.argsort(np.where(np.isnan(fh), np.inf, fh))
    valid = order[~np.isnan(fh[order])]
    picks = [("well-decoded participant", valid[-1]), ("median participant", valid[len(valid) // 2])]
    i = d["true_ids"][t]
    fig, axes = plt.subplots(2, 2, figsize=(13, 6.2))
    for r, (plab, p) in enumerate(picks):
        for c, (kind, others) in enumerate((("random (easy) lineup", d["easy"][t]), ("loudness-matched (hard) lineup", d["hard"][t]))):
            ax = axes[r, c]
            cand = np.r_[i, others][:50]
            s = S[p, t, cand].astype(float)
            prob = np.exp(s - s.max()); prob /= prob.sum()
            top = np.argsort(-prob)[:8]
            labels = [textwrap.shorten(str(d["pool"].clip_words.iloc[cand[k]]), 40, placeholder="…") for k in top]
            ax.barh(range(8), prob[top], color=["#0F6E56" if cand[k] == i else "#B4B2A9" for k in top])
            ax.set_yticks(range(8)); ax.set_yticklabels(labels, fontsize=8); ax.invert_yaxis()
            rank = int((prob > prob[0]).sum()) + 1
            ax.set_title("{}, {}: heard clip ranked {} of 50".format(plab.capitalize(), kind, rank), fontsize=9.5, loc="left")
            ax.set_xlabel("Model probability over the 50 candidates")
    fig.legend(handles=[Patch(color="#0F6E56", label="clip actually heard"), Patch(color="#B4B2A9", label="distractor")], frameon=False, loc="lower center", ncol=2)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    save(fig, "16_example_lineups.png", "What the decoder chooses: for one test clip, the eight most probable of 50 candidates under the wav2vec model (seed 1), for a well-decoded and a median participant, with random or loudness-matched distractors. Labels are the words in each 3 s clip.")


def write_readme():
    L = ["# Figures", "", "Generated from the frozen results by `python -m ext.make_figures`. The earlier figures in results/ (step_zero.png, fig_readout.png, fig_lineups50.png, fig_difficulty_curves.png, fig_probes.png, attention_map.png) are unchanged.", ""]
    for name in sorted(CAPTIONS):
        L += ["## " + name, "", "![{}]({})".format(name, name), "", CAPTIONS[name], ""]
    open(OUT + "README.md", "w").write("\n".join(L) + "\n")


def main():
    os.makedirs(OUT, exist_ok=True)
    failed = []
    for f in (fig_framework, fig_lineup_construction, fig_similarity, fig_reference_readers, fig_table2, fig_table3,
              fig_training_curves, fig_aim1_ingredients, fig_probes, fig_scalp_regions, fig_per_participant_accuracy,
              fig_per_participant_easy_hard, fig_p_forest, fig_anchor_check, fig_shuffled, fig_example_lineups):
        try:
            f()
        except Exception as e:
            plt.close("all")
            failed.append(f.__name__)
            print("FAILED", f.__name__, repr(e))
            traceback.print_exc(limit=2)
    write_readme()
    print("font:", FONT, "| figures written:", len(CAPTIONS), "| failed:", failed or "none")


if __name__ == "__main__":
    main()
