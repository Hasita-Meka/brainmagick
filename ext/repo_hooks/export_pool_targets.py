
"""Step 5.1: the target Y of every pool clip, through the repo's own processing.



    python -m ext.repo_hooks.export_pool_targets <name> <signature>

    e.g. w2v 4395629c | envelope 613a5eb4 | deepmel_s1 765c995a



Filled for this repo (R5, R6, R9, R10):

- Features come from the dataset's own FeaturesBuilder (R6). split_wav_as_block cuts the sound

  files at split edges, so each split has its own builder: a clip inside one split uses that

  split's builder and gets exactly the features the dataset produced in training or testing.

  A 'gap' clip, which straddles two splits, uses a builder over the whole, unsplit sound files.

- The features then go through solver._process_batch, the call the loss sees: the trained

  scaler (R5), the 150 ms trim, and for Deep Mel the trained speech module (R10).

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





def features(builder, t0, t1):

    out = builder(t0, t1)

    return out[0] if isinstance(out, (tuple, list)) else out





def targets(solver, template, feats):

    """Run a stack of [F, T] features through _process_batch and return the loss's targets."""

    n = len(feats)

    x = torch.stack(feats)

    x = solver.datasets.test.datasets[0].features.extract_features(x, solver.used_features.keys())

    batch = template.replace(

        meg=torch.zeros((n,) + tuple(template.meg.shape[1:]), dtype=template.meg.dtype),

        features=x,

        features_mask=torch.ones(x.shape, dtype=template.features_mask.dtype),

        subject_index=template.subject_index.repeat(n),

        recording_index=template.recording_index.repeat(n),

        _recordings=[], _event_lists=[])

    with torch.no_grad():

        _, out, _, reject = solver._process_batch(batch)

    if out is None or not bool(reject.all()):

        raise SystemExit("the scaler rejected a pool clip; check its features")

    return out.float().cpu()





def main(name, sig, chunk=64):

    pool = pd.read_csv("results/pool.csv")

    if "split" not in pool.columns:

        raise SystemExit(f"pool.csv has no 'split' column: {list(pool.columns)}")

    solver = load_solver(sig)

    uid, dsets = one_participant(solver)

    test = dsets["test"]

    ev = test.recording.events

    events = ev() if callable(ev) else ev

    starts = file_starts(events)

    s0, s1 = test._get_bounds_times(0)

    length = s1 - s0

    sr = float(solver.args.dset.sample_rate)

    builders = {s: d.features for s, d in dsets.items()}

    builders["gap"] = FeaturesBuilder(events, list(test.features.keys()),

                                      features_params=dict(test.features_params or {}),

                                      sample_rate=test.sample_rate,

                                      event_mask=bool(solver.args.dset.event_mask))

    template = next(iter(solver.make_loader(test, shuffle=False, batch_size=1)))

    T = template.features.shape[-1]

    Y, feats = [], []

    for seg, start, split in zip(pool.seg, pool.start, pool.split):

        t0 = round((starts[int(seg)] + float(start)) * sr) / sr

        f = features(builders.get(split, builders["gap"]), t0, t0 + length)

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

    print(f"{name}: participant {uid}, Y {Y.shape}, clips per split {pool.split.value_counts().to_dict()}")





if __name__ == "__main__":

    main(sys.argv[1], sys.argv[2])

