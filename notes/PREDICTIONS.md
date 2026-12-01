# Predictions and decision rule

Committed on 2026-12-01, before any lineup result from a trained model. Tag: predictions-v1.

The guide's target date for this file was Nov 9. The Aim 1 trainings finished before it was written, so their outcomes are recorded at the end as results, not predictions. No trained model has been read through the lineups yet, so everything about the lineup read-out below is a genuine prior commitment.

## Lineups

- Pool: one clip per word, [onset - 0.5 s, onset + 2.5 s], kept if it fits inside its sound file. N = 2,040 clips, 179 of them true test clips.
- Distractors exclude the clip itself, clips sharing audio with it (same file, onsets < 3 s apart) and clips repeating a run of >= 3 of its words (runs of function words only don't count). Share removed by the repeat rule: 0.19%.
- Hard lineup: the 49 eligible clips most similar to the true clip by cosine on the slow log envelope (8 Hz zero-phase low-pass). Cosine because the repo's get_scores does not centre (R4), so it matches the geometry the models' scoring sees. Ten equal-size similarity bands for the difficulty curve.
- Easy lineup: exact expectation over all eligible distractors.

## Metrics

- Primary: fraction beaten, F (chance 0.5). Secondary: top-1 and top-10 in 50-clip lineups, and the paper's top-10 over the ~190 test clips.
- Average within each participant, then across participants.

## Anchors and read-out

- Loudness anchor in the slow envelope space, the space the hard lineups are matched in; the raw-envelope anchor is reported as a robustness check. Even reader in each model's own target space. Isotropic Gaussian noise with 32 fixed draws per clip, matched to the model's across-participant mean F_easy.
- R = (F_hard - 0.5) / (F_easy - 0.5); p = (R - R_loud) / (R_even - R_loud).
- Uncertainty: two-way bootstrap over participants and clips, 2,000 replicates, 95% percentile intervals. Wilcoxon signed-rank tests across participants for paired comparisons.

## Decision rule

- p below 0.33 means the model relies mainly on loudness: on hard lineups it loses about as much as a loudness reader of the same accuracy.
- p from 0.33 to 0.67 means mixed reliance.
- p above 0.67 means the model relies mainly on information beyond loudness: it loses only about as much as its own target's geometry predicts.
- A model is placed in a zone only if p's 95% interval lies entirely inside it; otherwise it is reported as between the zones its interval spans.
- The envelope model validates the anchors if its R falls inside the bootstrap interval of R_loud at its own F_easy.

## What each outcome would mean

- If the paper's lexical and semantic account holds, wav2vec's p should sit above 0.67; if loudness drives its decoding, near 0.
- The envelope model should sit near 0, since it reads only loudness.
- If pretraining reduces reliance on loudness, Deep Mel's p should sit below wav2vec's.

## Aim 1 results (obtained before this file; recorded, not predicted)

- wav2vec target, regression vs contrastive loss: regression is at chance, 5.26 +/- 0.01% top-10 over three seeds, against 28.2 +/- 2.5% with the contrastive loss.
- Envelope vs Deep Mel vs wav2vec, paper-style top-10: 10.7 +/- 1.9% vs 21.2 +/- 2.7% vs 28.2 +/- 2.5% (mean +/- SD over three seeds).
- No subject layer: 20.6 +/- 2.1% (SEM 1.2), against 28.2% with it (paper: 25.7% to 20.2%).
