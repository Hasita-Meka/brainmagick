# Demo data and how to use it

Exported from the frozen results (tags results-frozen and probes-frozen) by `python -m ext.make_demo_data`. Everything is static. Serve the folder over HTTP (GitHub Pages works): browsers block fetch() from file:// pages, so opening index.html from disk will not load the data.

## Files in demo/data

- `manifest.json`: P = 33 participants, T = 181 test clips, K = 250 candidates per test clip, plus `participants`, `scores` (lo and hi per condition), `slots`, `bands` and `clips`.
- `slots[t][k]`: the pool clip id of candidate k for test clip t. Slot 0 is the clip the participant heard; slots 1-49 are its 49 loudness-matched distractors, most similar first; slots 50-249 are 200 random eligible distractors (any prefix is a random easy lineup).
- `bands[t][k]`: the loudness-similarity band (0-9) of each distractor relative to the heard clip, -1 for slot 0. Band 0 is the most similar (`band0_most_similar` is true in extra.json).
- `clips[id]`: `seg` (sound file 1-12), `start` (seconds into that file; every clip lasts 3 s), `clip_words` (the words in the clip) and `split`.
- `scores_<condition>.i16`: little-endian int16, shape [P][T][K], index (p * T + t) * K + k. Score = lo + (q + 32767) / 65534 * (hi - lo), with lo and hi from `manifest.scores[condition]`. q = -32768 means that participant has no window for that clip: skip it.
- `extra.json`: `labels` (a display name per condition), `band0_most_similar`, `readout` (pooled lineup results per model; each value is [estimate, 95% low, 95% high]), `probes` (probe results), `regions` (centre and sensors removed per region) and `layout` (sensor `positions` in [0, 1] x [0, 1] with the front of the head at the top, `names`, `valid` and mean attention `weights`), enough for a clickable scalp map.
- `audio/seg1.mp3` to `seg12.mp3`: the 12 sound files, mono, 96 kbps constant bitrate so that seeking lands on a clip's start.

## Conditions

- `w2v`: wav2vec 2.0 target, the main model, seed 1 (signature 4395629c).
- `deepmel`: Deep Mel target, seed 1 (765c995a).
- `envelope`: loudness envelope target, seed 1 (613a5eb4).
- `w2v_mean_layer`: wav2vec, every participant given the average subject layer.
- `w2v_donor`: wav2vec, every participant given another participant's subject layer (shuffle 0 of 5).
- `w2v_no_frontopolar`, `w2v_no_fronto_central`, `w2v_no_left_temporal`, `w2v_no_right_temporal`, `w2v_no_occipital`: wav2vec with that scalp region removed from the spatial attention.

## Using lineup-core.js

- `loadDemo('data')` reads the manifest; `scoresFor(D, name)` fetches one condition's scores once and caches them.
- `lineup(D, q, name, p, t, kind, size, band)` returns the ranked candidates for participant index p (0-32) and test clip t (0-180): kind 'hard' or 'easy', size 2-50 including the heard clip, or a band 0-9 (null otherwise). Each item has `clip`, `heard` and `score`.
- `probabilities(items)` adds the model's softmax probability over the lineup (the paper's Eq. 2); `play(D, clipId)` plays that clip's 3 s.
- If no item has `heard: true`, that participant has no window for that clip; pick another.

```js
import { loadDemo, scoresFor, lineup, probabilities, play } from './lineup-core.js';
const D = await loadDemo('data');
const q = await scoresFor(D, 'w2v');
const items = probabilities(lineup(D, q, 'w2v', 0, 0, 'hard', 10));  // participant 0, clip 0, 10 loudness-matched candidates
```

## Numbers and figures for the page

- notes/RESULTS.md (lineup results), notes/AIM1.md (ablations and probes) and notes/PREDICTIONS.md (the committed decision rule).
- Figures in results/: fig_readout.png, fig_lineups50.png, fig_difficulty_curves.png, fig_probes.png, attention_map.png and step_zero.png.

## Credits

- Audio: the LibriVox recording of Alice's Adventures in Wonderland, chapter 1 (public domain).
- EEG: Brennan and Hale (2019), released under CC BY 4.0.
- Method and code: Defossez et al. (2023), facebookresearch/brainmagick (CC BY-NC 4.0).
