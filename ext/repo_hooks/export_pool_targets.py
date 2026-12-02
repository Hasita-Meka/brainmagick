
"""Step 5.1: the target Y of every pool clip, through the repo's own processing.

    python -m ext.repo_hooks.export_pool_targets <name> <signature>
    e.g. w2v 4395629c | envelope 613a5eb4 | deepmel_s1 765c995a

Filled for this repo (R5, R6, R9, R10):
- Timing: each clip starts where the dataset would start that word's window: the word's own
  EEG trigger, put on the 120 Hz grid with the repo's Frequency.to_ind, plus tmin (-0.5 s).
  Starting from the word table's onset instead puts some clips one sample off, which changes
  wav2vec's frames. Triggers come from one participant (the first test recording), the same
  convention run_eval_probs uses for its candidates: each segment's target comes from the
  first participant who has it.
- Features: the dataset's own FeaturesBuilder (R6). split_wav_as_block cuts the sound files at
  split edges, so each split has its own builder. A clip uses the builder of a split whose
  sound pieces cover it fully (test first, then valid, then train), so it gets exactly the
  features the dataset would give a window there. A clip no single piece covers uses a
  builder over the whole, unsplit sound files.
- Processing: the features go through solver._process_batch, the call the loss sees: the
  trained scaler (R5), the 150 ms trim and, for Deep Mel, the trained speech module (R10).
Writes results/Y_<name>.npy, [N, F, T] float16, rows in pool.csv order.
"""
import sys

import numpy as np
import pandas as pd
import torch

from bm import play
from bm.features import FeaturesBuilder


def seg_of(path):
    return int(str(path).split("SoundFile")[-1].split(".wav")[0])


def load_solver(sig):
    solver = play.get_solver_from_sig(sig)
    solver.model.eval()
    solver.loss.eval()
    if hasattr(solver, 'all_models'):
        solver.all_models.eval()
    if getattr(solver, 'feature_model', None) is not None:
        solver.feature_model.eval()
    return solver


def one_participant(solver):
    uid = solver.datasets.test.datasets[0].recording.subject_uid
    out = {}
    for split in ("train", "valid", "test"):
        out[split] = next(d for d in getattr(solver.datasets, split).datasets
                          if d.recording.subject_uid == uid)
    return uid, out


def file_starts(events):
    """{seg: start of that sound file in recording time}, from the unsplit sound events."""
    snd = events[events.kind == "sound"]
    starts = {}
    for _, s in snd.iterrows():
        off = s.get("offset", 0.0)
        off = 0.0 if pd.isna(off) else float(off)
        starts.setdefault(seg_of(s.filepath), float(s.start) - off)
    return starts


def pieces(dset):
    """(start, end) of each sound piece in this split's events, in recording time."""
    snd = dset.events[dset.events.kind == "sound"].sort_values("start")
    starts = list(snd.start)
    nxt = starts[1:] + [float("inf")]
    return [(s0, s0 + d if not pd.isna(d) else n) for s0, d, n in zip(starts, snd.duration, nxt)]


def covers(spans, t0, t1):
    return any(a <= t0 + 1e-6 and t1 <= b + 1e-6 for a, b in spans)


def features(builder, t0, t1):
    out = builder(t0, t1)
    return out[0] if isinstance(out, (tuple, list)) else out


def targets(solver, template, feats):
    """Run a stack of [F, T] features through _process_batch and return the loss's targets."""
    n = len(feats)
    x = torch.stack(feats)
    batch = template.replace(
        meg=torch.zeros((n,) + tuple(template.meg.shape[1:]), dtype=template.meg.dtype),
        features=x,
        features_mask=torch.ones(x.shape, dtype=template.features_mask.dtype),
        subject_index=template.subject_index.repeat(n),
        recording_index=template.recording_index.repeat(n),
        _recordings=list(template._recordings[:1]) * n,
        _event_lists=list(template._event_lists[:1]) * n)
    with torch.no_grad():
        _, out, _, reject = solver._process_batch(batch)
    if out is None or not bool(reject.all()):
        raise SystemExit("the scaler rejected a pool clip; check its features")
    return out.float().cpu()


def main(name, sig, chunk=64):
    pool = pd.read_csv("results/pool.csv")
    solver = load_solver(sig)
    uid, dsets = one_participant(solver)
    test = dsets["test"]
    ev = test.recording.events
    events = ev() if callable(ev) else ev
    starts = file_starts(events)
    words = np.sort(events[events.kind == "word"].start.to_numpy())
    sr = test.sample_rate
    tmin_s = float(solver.args.dset.tmin)
    tmin = sr.to_ind(tmin_s)
    a0, b0 = test._get_bounds_times(0)
    length = b0 - a0
    order = [(s, dsets[s].features, pieces(dsets[s])) for s in ("test", "valid", "train")]
    whole = FeaturesBuilder(events, list(test.features.keys()),
                            features_params=dict(test.features_params or {}),
                            sample_rate=sr, event_mask=bool(solver.args.dset.event_mask))
    template = next(iter(solver.make_loader(test, shuffle=False, batch_size=1)))
    T = template.features.shape[-1]
    keys = solver.used_features.keys()
    Y, feats, used, far = [], [], {}, 0
    for seg, start in zip(pool.seg, pool.start):
        onset = starts[int(seg)] + float(start) - tmin_s
        w = words[np.argmin(np.abs(words - onset))]
        if abs(w - onset) > 0.02:
            far += 1
            w = onset
        t0 = sr.to_sec(sr.to_ind(w) + tmin)
        t1 = t0 + length
        src, b = next(((s, bld) for s, bld, sp in order if covers(sp, t0, t1)), ("whole", whole))
        used[src] = used.get(src, 0) + 1
        f = b.extract_features(features(b, t0, t1)[None], keys)[0]
        if not f.shape[-1] == T:
            raise SystemExit(f"clip at seg {seg}, {start:.3f} s gave {f.shape[-1]} samples, want {T}")
        feats.append(f)
        if len(feats) == chunk:
            Y.append(targets(solver, template, feats))
            feats = []
    if feats:
        Y.append(targets(solver, template, feats))
    Y = torch.cat(Y).numpy().astype(np.float16)
    np.save(f"results/Y_{name}.npy", Y)
    print(f"{name}: participant {uid}, Y {Y.shape}, builders used {used}, clips with no trigger within 20 ms: {far}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
