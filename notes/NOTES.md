# Repo facts (Part 2)

Filled from the code and stored configs of github.com/Hasita-Meka/brainmagick, branch project.

| # | Question | Answer | Where |
|---|---|---|---|
| R1 | Override that switches the speech target, and its value for each | `dset.features`: `['Wav2VecTransformer']` (wav2vec, default), `['MelSpectrum']` (mel), `['MelSpectrum']` plus `feature_model=deep_mel` (Deep Mel), `['Envelope']` (ours) | bm/grids/nmi/main_table.py; outputs/xps/4395629c/.hydra/config.yaml line 80 |
| R2 | Override that removes the subject layer; override that selects the regression loss | `simpleconv.subject_layers=false`; `optim.loss=mse` | bm/grids/nmi/ablation_final.py line 49; main_table.py base-model entries |
| R3 | Keys for the seed and the batch size | `seed` (default 2036); `optim.batch_size` (config default 32; clip_conv sets 256, with `max_batches: 1200`) | bm/conf/config.yaml lines 33, 48; bm/conf/model/clip_conv.yaml lines 27-28 |
| R4 | get_scores: divides by the candidate norm? normalizes the estimate? trims time? centres? | Divides each candidate by its L2 norm over channels and time; the estimate is not normalized; trims to clip.tmin/tmax, which are null (no trim); no centring (clip.center false), no pooling, no linear layer | bm/losses.py lines 77-95; outputs/xps/4395629c/.hydra/config.yaml lines 35-43 |
| R5 | Mel feature class and file; how features are normalized; where the statistics come from | `MelSpectrum`: mel power, then log10(power + 1e-5) inside `_compute`; 120 mels, n_fft 512. Scalers are fit on the training windows at the start of training (log: 'Fitting scalers' over the 33 recordings); scaler class to confirm in bm/norm.py | bm/features/audio.py; bm/conf/features_defaults/features_defaults.yaml; bm/solver.py, bm/norm.py |
| R6 | The function that builds batch.features for a window | `SegmentDataset._get_feature(idx)`: `_get_bounds_times(idx)`, then `self.features(start, stop)` (a FeaturesBuilder) | bm/dataset.py lines 323-344 |
| R7 | SubjectLayers: attribute and shape. Spatial attention: class, dropout block, softmax line | To read (needed for the probes) | bm/models/ |
| R8 | run_eval_probs: how it loads an XP, its test loop, what it saves per window | Loads with `play.get_solver_from_sig(sig, override_cfg)`; takes `sigs=[...]` or `grid_name=...` and skips signatures already evaluated; saves acc.csv, metadata.csv, negative_stats.csv, probs_segment.pth, solver_config.yaml and vocab_segment.pth to outputs/eval/signatures/<sig>/. Test-loop details to read | scripts/run_eval_probs.py lines 185-217, 391-483 |
| R9 | Brennan loader: word table, sound files, onsets, split assignment, test-window start | Words: AliceChapterOne-EEG.csv, 2,129 rows (Segment = sound file, onset in seconds within it). Sounds: audio/DownTheRabbitHoleFinal_SoundFile<N>.wav. Each file starts in EEG time at its first word's EEG time minus that word's onset. Splits: sentence blocks of at least 6 s, 20% test and 10% valid, seed 12; wav files cut at block edges. Train and valid windows every 0.5 s; test windows start 0.5 s before each word | bm/studies/brennan2019.py lines 128-147; bm/dataset.py lines 487-505; stored config dset lines 53-79 |
| R10 | Deep Mel: speech-module attribute and output width F | To read (needed for Deep Mel's targets) | bm/conf/feature_model/deep_mel.yaml |

## Experiment signatures (step 1.6)

| Run | Signature | Notes |
|---|---|---|
| wav2vec (main) | 4395629c, ba38d581, 5dcd85a2 | seeds 2036, 2037, 2038 |
| Deep Mel | 765c995a, 0a01dee9, 2fe8bdbf | seeds 2036, 2037, 2038 |
| mel + CLIP | 04966af2, 5be341d4, 34f042ed | seeds 2036, 2037, 2038 |
| mel, regression | 413c5356, 9c6ed694, dc2a44b8 | seeds 2036, 2037, 2038 |
| no subject layer | 533259f7, f75ef560, 5d7b89a1 | the wav2vec runs plus `simpleconv.subject_layers=false` |
| envelope target | 613a5eb4, a73b197d, 260323cb | the wav2vec runs plus `dset.features=['Envelope']` |
| wav2vec, regression loss | f4f569b3, 50d5eb74, 9f4760c7 | the wav2vec runs plus `optim.loss=mse` |

## One-GPU batch rule (step 3.1)

Batch size for every run: 256 (why: one V100 32 GB fits it, it keeps the paper's samples per update, and clip_conv already sets it). Deviation: one GPU instead of the paper's two, so each batch's negatives come from 256 windows instead of 128.

## Envelope check (step 6.1)

Repo `Envelope` against ext/envelope.py, per sound file: r = 0.982 to 0.992 as computed, and 0.994 to 0.998 after an 8 Hz low-pass, the version the lineups use. Standardizing the audio first changes nothing, so the gap is in fast fluctuations (likely the repo's nearest-neighbour resampling from 125 to 120 frames/s and the mel filters' low-frequency coverage), not in the floor.

## Run log (Parts 3 and 6)

| Model | Seed | Signature | Batch | Epochs (best) | Wall time | Top-10, paper metric | F_easy |
|---|---|---|---|---|---|---|---|
| wav2vec | 2036 | 4395629c | 256 | 14 (4) | 59 min | 27.81 | |
| wav2vec | 2037 | ba38d581 | 256 | 14 (4) | 50 min | 25.84 | |
| wav2vec | 2038 | 5dcd85a2 | 256 | 16 (6) | 54 min | 30.84 | |
| Deep Mel | 2036 | 765c995a | 256 | 17 (7) | 53 min | 24.02 | |
| Deep Mel | 2037 | 0a01dee9 | 256 | 16 (6) | 44 min | 18.55 | |
| Deep Mel | 2038 | 2fe8bdbf | 256 | 16 (6) | 49 min | 20.91 | |
| envelope | 2036 | 613a5eb4 | 256 | 23 (13) | 91 min | 11.33 | |
| envelope | 2037 | a73b197d | 256 | 22 (12) | 62 min | 12.24 | |
| envelope | 2038 | 260323cb | 256 | 23 (13) | 61 min | 8.60 | |
| wav2vec, regression | 2036 | f4f569b3 | 256 | 15 (5) | 87 min | 5.25 | |
| wav2vec, regression | 2037 | 50d5eb74 | 256 | 12 (2) | 58 min | 5.27 | |
| wav2vec, regression | 2038 | 9f4760c7 | 256 | 12 (2) | 54 min | 5.27 | |
| no subject layer | 2036 | 533259f7 | 256 | 16 (6) | 50 min | 21.90 | |
| no subject layer | 2037 | f75ef560 | 256 | 14 (4) | 47 min | 18.12 | |
| no subject layer | 2038 | 5d7b89a1 | 256 | 16 (6) | 50 min | 21.77 | |

## Results-phase notes (Dec 2)

- R10: Deep Mel's targets come from its trained speech module applied to the mel features in the solver's batch processing; its output is 768 channels wide (Y_deepmel: 2040 x 768 x 343).
- Exports put every solver module in evaluation mode. Before that, Deep Mel's speech module ran in training mode, its BatchNorm used batch statistics, and the target gap for S01 was 0.07 to 0.11; after, 2.1e-4.
- Pool clip starts come from the first test participant's word triggers on the 120 Hz grid, not the word table's onsets, which were one sample off for about 6% of clips. Other participants' triggers differ by a sample, the same convention run_eval_probs uses.
- R7: SubjectLayers (bm/models/common.py:45) keeps weights [n_subjects, C, C], gathered by subject index; ChannelMerger (common.py:312) sets the softmax scores of sensors within 0.2 of a random point to -inf, during training only, then softmaxes over sensors. In SimpleConv they are model.merger (simpleconv.py:108, applied at 211) and model.subject_layers (127, applied at 217). The probe patch adds an evaluation-time ban around a fixed centre and records positions and weights.
