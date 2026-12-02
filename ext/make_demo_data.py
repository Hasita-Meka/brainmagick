
"""Step 9.1: the demo's data, exported from the frozen results only.



    python -m ext.make_demo_data



Writes demo/data/manifest.json and one scores_<name>.i16 per model or probe condition the demo

shows (ext/demo_export.py: 250 candidates per window, 16-bit scores), demo/data/extra.json (labels,

band order, frozen read-out and probe numbers, sensor layout), and constant-bitrate MP3s of the

sound files in demo/data/audio/seg<N>.mp3, as lineup-core.js expects."""

import json

import shutil

import subprocess

from pathlib import Path



import numpy as np

import pandas as pd



from . import demo_export as DX



R = "results/"

OUT = Path("demo/data")

CONDS = {

    "w2v": ("S_w2v_s1_own", "wav2vec 2.0 target"),

    "deepmel": ("S_deepmel_s1_own", "Deep Mel target"),

    "envelope": ("S_envelope_s1_own", "Loudness envelope target"),

    "w2v_mean_layer": ("S_w2v_s1_mean_layer", "wav2vec, average subject layer"),

    "w2v_donor": ("S_w2v_s1_donor0", "wav2vec, another participant's subject layer"),

}

for r in ("frontopolar", "fronto_central", "left_temporal", "right_temporal", "occipital"):

    CONDS["w2v_no_" + r] = ("S_w2v_s1_no_" + r, "wav2vec, " + r.replace("_", " ") + " sensors removed")





def ffmpeg():

    exe = shutil.which("ffmpeg")

    if exe:

        return exe

    try:

        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()

    except Exception:

        return None





def curve(b):

    if isinstance(b, dict):

        b = [b[k] for k in sorted(b, key=lambda x: int(x))]

    b = np.asarray(b, float)

    return b[:, 0] if b.ndim == 2 else b





def main():

    z = np.load(R + "lineups.npz")

    pool = pd.read_csv(R + "pool.csv")

    slots, bands = DX.candidate_slots(z["true_ids"], np.load(R + "eligible.npy"), z["hard"], z["band"])

    scores = {k: np.load(R + f + ".npy") for k, (f, _) in CONDS.items()}

    DX.export(OUT, scores, slots, bands, pool, participants=np.load(R + "participants.npy"))

    env = curve(json.load(open(R + "report_envelope_s1.json"))["band_curve"])

    lay = np.load(R + "sensor_layout.npz")

    extra = {

        "labels": {k: lab for k, (_, lab) in CONDS.items()},

        "band0_most_similar": bool(env[0] < env[-1]),

        "readout": {f: json.load(open(R + "readout_" + f + ".json")) for f in ("w2v", "deepmel", "envelope")},

        "probes": json.load(open(R + "probes.json")),

        "regions": json.load(open(R + "probe_conditions.json")),

        "layout": {"positions": lay["positions"].round(3).tolist(), "names": [str(n) for n in lay["names"]],

                   "valid": lay["valid"].tolist(), "weights": lay["weights"].round(5).tolist()},

    }

    (OUT / "extra.json").write_text(json.dumps(extra))

    print("slots", slots.shape, "conditions", len(CONDS), "band 0 is the most similar:", extra["band0_most_similar"])

    exe = ffmpeg()

    (OUT / "audio").mkdir(parents=True, exist_ok=True)

    if exe is None:

        print("no ffmpeg found: audio not converted")

    else:

        for seg, path in pd.read_csv("notes/sound_files.csv")[["seg", "path"]].itertuples(index=False):

            subprocess.run([exe, "-y", "-loglevel", "error", "-i", str(path), "-ac", "1", "-codec:a", "libmp3lame",

                            "-b:a", "96k", str(OUT / "audio" / "seg{}.mp3".format(int(seg)))], check=True)

        print("audio converted:", len(list((OUT / "audio").glob("*.mp3"))), "files")

    total = sum(f.stat().st_size for f in OUT.rglob("*") if f.is_file())

    print("demo/data: {:.1f} MB in {} files".format(total / 1e6, sum(1 for f in OUT.rglob("*") if f.is_file())))





if __name__ == "__main__":

    main()

