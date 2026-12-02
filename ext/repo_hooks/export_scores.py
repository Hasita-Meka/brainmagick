
"""Step 5.2: score every test window against every pool clip with the repo's own scoring.

    python -m ext.repo_hooks.export_scores <signature> <name> <seed> [condition]

Copied from scripts/run_eval_probs.py (R8): the solver comes from play.get_solver_from_sig, the
test loader is solver.make_loader over the test datasets in order, brain estimates Z and targets
come from solver._process_batch, and models trained without the CLIP loss are scored with a
ClipLoss built from the run's config, as run_eval_probs does. Each window's sound file and start
come from its own dataset (_get_bounds_times and its sound events, R9), so the audio window's
start is used, not the EEG's. Windows that start outside every pool clip are skipped.
The target-gap check (guide 5.3) is reported for the participant the pool was built from, where
it should pass, and separately for the others, whose own triggers can put a window one sample
away; run_eval_probs scores everyone against the first participant's targets in the same way.
Writes results/S_<name>_s<seed>_<condition>.npy, true_ids.npy, participants.npy and, for
condition 'own', results/G_<name>.npy.
"""
import sys

import numpy as np
import pandas as pd
import torch
from torch.utils.data import ConcatDataset

from bm import play
from bm.losses import ClipLoss

TOL = 1 / 120


def seg_of(path):
    return int(str(path).split("SoundFile")[-1].split(".wav")[0])


def load(sig):
    solver = play.get_solver_from_sig(sig)
    solver.model.eval()
    solver.loss.eval()
    if hasattr(solver, 'all_models'):
        solver.all_models.eval()
    if getattr(solver, 'feature_model', None) is not None:
        solver.feature_model.eval()
    if solver.args.optim.loss == "clip":
        clip = solver.loss
    else:
        clip = ClipLoss(**solver.args.clip, dset_args=solver.args.dset)
    clip.eval()
    datasets = solver.datasets.test.datasets
    loader = solver.make_loader(ConcatDataset(datasets), shuffle=False, batch_size=100)
    return solver, clip, loader, datasets


def window_table(datasets, pool):
    """One row per test window, in loader order: the seg and sound-file start of the piece that
    contains the window's start, and the pool clip starting there (-1 if none)."""
    by_seg = {int(s): g.start for s, g in pool.groupby("seg")}
    rows = []
    for dset in datasets:
        snd = dset.events[dset.events.kind == "sound"].sort_values("start").reset_index(drop=True)
        starts = list(snd.start)
        nxt = starts[1:] + [float("inf")]
        ends = [s0 + d if not pd.isna(d) else n for s0, d, n in zip(starts, snd.duration, nxt)]
        offs = list(snd.get("offset", pd.Series([0.0] * len(snd))).fillna(0.0))
        segs = [seg_of(p) for p in snd.filepath]
        for idx in range(len(dset)):
            t, _ = dset._get_bounds_times(idx)
            hit = [k for k in range(len(starts)) if starts[k] <= t + 1e-6 < ends[k]]
            if not hit:
                rows.append((-1, np.nan, -1))
                continue
            k = hit[-1]
            seg, s = segs[k], t - starts[k] + offs[k]
            clip = -1
            if seg in by_seg:
                gap = (by_seg[seg] - s).abs()
                if gap.min() <= TOL:
                    clip = int(gap.idxmin())
            rows.append((seg, s, clip))
    return pd.DataFrame(rows, columns=["seg", "start", "clip"])


def score_test_windows(solver, clip, loader, wins, Yp, chunk=256):
    builder = solver.datasets.test.datasets[0].features
    keys = solver.used_features.keys()
    rows, scores, pos = [], [], 0
    with torch.no_grad():
        for batch in loader:
            n = len(batch.meg)
            info = wins.iloc[pos:pos + n].reset_index(drop=True)
            pos += n
            info["participant"] = batch.subject_index.cpu().numpy()
            x = builder.extract_features(batch.features, keys)
            Z, Yb, _, reject = solver._process_batch(batch.replace(features=x))
            if Z is None:
                continue
            info = info[reject.cpu().numpy()].reset_index(drop=True)
            keep = (info['clip'] >= 0).to_numpy()
            if not keep.any():
                continue
            k = torch.as_tensor(keep, device=Z.device)
            Z, Yb, info = Z[k], Yb[k].float(), info[keep].reset_index(drop=True)
            Yc = Yp[torch.as_tensor(info['clip'].to_numpy(), device=Yp.device)].float()
            info["gap"] = ((Yb - Yc).flatten(1).norm(dim=1) / Yb.flatten(1).norm(dim=1)).cpu().numpy()
            scores.append(torch.cat([clip.get_scores(Z, Yp[j:j + chunk].float())
                                     for j in range(0, len(Yp), chunk)], dim=1).half().cpu())
            rows.append(info)
    if not pos == len(wins):
        raise SystemExit(f"the loader gave {pos} windows but the table has {len(wins)}")
    out = pd.concat(rows, ignore_index=True)
    p0 = out['participant'].iloc[0]
    mine = out.loc[out['participant'] == p0, 'gap']
    rest = out.loc[~(out['participant'] == p0), 'gap']
    print(f"target gap, the participant the pool was built from: max {mine.max():.1e} (want < 1e-3)")
    print(f"target gap, other participants: median {rest.median():.1e}, share above 1e-3: {(rest > 1e-3).mean():.2f}")
    return out, torch.cat(scores).numpy()


def assemble(win, flat, n_pool):
    assert not win.duplicated(["participant", "clip"]).any(), "two windows map to one (participant, clip)"
    true_ids, parts = np.sort(win['clip'].unique()), np.sort(win['participant'].unique())
    S = np.full((len(parts), len(true_ids), n_pool), np.nan, np.float16)
    S[np.searchsorted(parts, win['participant']), np.searchsorted(true_ids, win['clip'])] = flat
    return S, true_ids, parts


def gram(clip, Yp, rows=128, cols=1024):
    """G[i, c] = get_scores(Y_i -> Y_c) over the whole pool, in chunks (the anchors' input)."""
    with torch.no_grad():
        return torch.cat([torch.cat([clip.get_scores(Yp[a:a + rows].float(), Yp[b:b + cols].float())
                                     for b in range(0, len(Yp), cols)], dim=1).cpu()
                          for a in range(0, len(Yp), rows)]).double().numpy()


def main(sig, name, seed, cond="own"):
    pool = pd.read_csv("results/pool.csv")
    Yp = torch.from_numpy(np.load(f"results/Y_{name}.npy")).cuda()
    solver, clip, loader, datasets = load(sig)
    wins = window_table(datasets, pool)
    owner = np.repeat(np.arange(len(datasets)), [len(d) for d in datasets])
    matched = (wins['clip'] >= 0).to_numpy()
    per = pd.Series(matched).groupby(owner).sum()
    print(f"test windows: {len(wins)}, matched to a pool clip: {int(matched.sum())} "
          f"({per.min()} to {per.max()} per participant)")
    win, flat = score_test_windows(solver, clip, loader, wins, Yp)
    S, true_ids, parts = assemble(win, flat, len(pool))
    np.save(f"results/S_{name}_s{seed}_{cond}.npy", S)
    np.save("results/true_ids.npy", true_ids)
    np.save("results/participants.npy", parts)
    if cond == "own":
        np.save(f"results/G_{name}.npy", gram(clip, Yp))
    print(S.shape, "test clips:", len(true_ids), "participants:", len(parts))


if __name__ == "__main__":
    main(*sys.argv[1:])
