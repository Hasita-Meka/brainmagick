# Lineup read-out: results

Frozen on 2026-12-02 (tag `results-frozen`). The decision rule and predicted outcomes are in `notes/PREDICTIONS.md` (tag `predictions-v1`), committed before any trained model was read through the lineups. The numbers below are generated from the frozen files in `results/`: readout_*.json (seeds pooled), report_*.json (one per seed), diagnostics.json and step_zero_report.json. Intervals are 95% two-way bootstrap intervals over participants and clips; they do not resample training seeds.

## Checks

- Targets: for participant S01, the largest gap between the repo's batch targets and our pool targets is 2.1e-4 to 2.4e-4 for every export (threshold 1e-3). Deep Mel's exports needed its speech module in evaluation mode: in training mode its BatchNorm layers made each clip's target depend on the other clips in its batch.
- Paper-style top-10 (%) from the score matrices, seeds 1/2/3, against the repo's run_eval_probs: wav2vec 28.9 / 26.4 / 31.7 against 27.8 / 25.8 / 30.8; Deep Mel 23.9 / 16.5 / 20.7 against 24.0 / 18.6 / 20.9; Envelope 11.3 / 12.6 / 9.0 against 11.3 / 12.2 / 8.6. Ours ranks among 181 test clips rather than 190. Deep Mel seed 2 is 2.1 points lower than the repo's number because our targets are computed in evaluation mode; the reproduction table keeps the repo's numbers.
- Power check (a simulated reader of the whole target, run through the full read-out): p deepmel 1.02 [0.93, 1.10]; deepmel2 0.98 [0.78, 1.20]; deepmel3 1.04 [0.88, 1.21]; envelope 1.46 [0.80, 2.96]; w2v 1.00 [0.94, 1.06].
- Split check: training-audio and held-out distractors give the same easy score for every model and seed (largest difference 0.010), so distractors were not restricted to held-out audio. The post-freeze section below shows this check pools two opposite effects.
- Shuffled control (chance 0.5): envelope 0.488 to 0.496, Deep Mel 0.501 to 0.514, wav2vec 0.516 to 0.548. For wav2vec seed 1 it is the same for clips from other sound files (0.546) as for nearby ones (0.537), so it is not shared context between neighbouring clips; see the post-freeze section.

## Read-out, three seeds pooled

| Model | F_easy | F_hard | R | R_loud | R_even | p | Zone (committed rule) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| wav2vec | 0.78 [0.75, 0.80] | 0.71 [0.69, 0.73] | 0.76 [0.72, 0.80] | 0.65 [0.63, 0.68] | 0.96 [0.96, 0.97] | 0.34 [0.20, 0.46] | between loudness-driven and mixed |
| Deep Mel | 0.70 [0.68, 0.73] | 0.62 [0.61, 0.64] | 0.59 [0.54, 0.64] | 0.63 [0.60, 0.66] | 0.85 [0.83, 0.86] | -0.25 [-0.62, 0.02] | loudness-driven |
| Envelope | 0.58 [0.56, 0.61] | 0.52 [0.50, 0.54] | 0.27 [0.05, 0.45] | 0.59 [0.52, 0.66] | n/a | n/a | no position; see the anchor check |

Per seed (seeds 1, 2, 3):

- wav2vec: R 0.79, 0.67, 0.81; p 0.43 [0.30, 0.55], 0.09 [-0.11, 0.26], 0.46 [0.34, 0.58].
- Deep Mel: R 0.73, 0.52, 0.52; p 0.34 [0.13, 0.53], -0.56 [-1.20, -0.10], -0.53 [-1.00, -0.18].
- Envelope: R 0.36, 0.47, -0.19.

Top-10 in 50-clip lineups, averaged over seeds (chance 20%): wav2vec 58% with random distractors, 46% with loudness-matched ones; Deep Mel 45% with random distractors, 32% with loudness-matched ones; Envelope 30% with random distractors, 18% with loudness-matched ones.

## Against the committed rule and predictions

- wav2vec: p 0.34 [0.20, 0.46], between loudness-driven and mixed. The paper's lexical and semantic account predicted p above 0.67, which the interval excludes; decoding driven by loudness predicted p near 0, which it also excludes. With the raw-envelope anchor (committed robustness check): p 0.27 [0.12, 0.40], the same description.
- Deep Mel: p -0.25 [-0.62, 0.02], loudness-driven; with the raw-envelope anchor -0.49 [-0.97, -0.14]. The predicted outcome if pretraining reduces reliance on loudness, Deep Mel below wav2vec, is observed: wav2vec minus Deep Mel is 0.59 [0.36, 0.92] in p and 0.17 [0.12, 0.22] in R. Across training seeds the evidence is weaker: 8 of the 9 seed pairings favour wav2vec, and with three seeds per model a rank test cannot go below p = 0.10.
- Envelope: the committed criterion for validating the anchors is that its R falls inside the loudness anchor's interval. It fails in every loudness space tested: slow envelope (committed): R 0.27 against 0.59 [0.52, 0.66], difference -0.32 [-0.55, -0.14]; raw envelope: R 0.27 against 0.63 [0.56, 0.69], difference -0.35 [-0.58, -0.17]; the envelope model's own targets: R 0.27 against 0.66 [0.58, 0.72], difference -0.38 [-0.62, -0.21]. As predicted for a loudness decoder, its accuracy on loudness-matched lineups is at chance.

## How to read these numbers

- The anchors are not validated. Their noise model, the true target plus isotropic Gaussian noise, loses less on loudness-matched lineups than a trained envelope decoder does at the same accuracy, so it is too forgiving, and it may be for the whole-target reader too. The zone labels follow the committed rule but rest on that unvalidated scale. Deep Mel's negative p fits the same picture.
- What does not depend on the anchors: on the same lineups, wav2vec keeps 0.76 of its above-chance margin, Deep Mel 0.59 and the envelope model 0.27; the 50-clip numbers show the same ordering. The anchor curves change by only about 0.03 across these models' easy scores, so differences in accuracy do not explain the ordering under the anchors' own model.
- Training seeds vary a lot (one wav2vec seed retains less than one Deep Mel seed), and the intervals do not include that variation.
- Narrowed claim: on Brennan EEG, a substantial part of what all three decoders use is lost when the wrong candidates share the true clip's loudness contour; wav2vec loses less than Deep Mel, and what it keeps is not identified by this test.

## Post-freeze, exploratory: the shuffled-control offset

Not part of the committed analysis (results/exploratory_shuffled.json, seed 1 of each model). Every test window is paired with every test clip that does not overlap its own, and we measure the share of distractors that clip beats; chance is 0.5.

- wav2vec: 0.543 of all eligible distractors and 0.532 of the clip's loudness-matched lineup. Against other test clips it is at chance (0.499); against training, validation and gap clips it is 0.541, 0.558 and 0.552. So the offset is a preference for test-split clips as a group, present on both lineup types.
- The targets carry the same structure: with one test clip's noise-free wav2vec target as the estimate, another test clip beats 0.727 of its eligible distractors and 0.770 of its loudness-matched lineup. Why test clips cluster in wav2vec's space is not identified. Deep Mel shows a weaker version (model 0.516, target 0.569); the envelope model none (model 0.496, target 0.482).
- The split check missed it because it pools validation clips, which are slightly disfavoured, with test clips, which are favoured.
- Effect on the read-out: the paper-style metric ranks only test clips, so it is unaffected. Subtracting each lineup type's shuffled baseline from F barely changes retention for seed 1: wav2vec 0.79 (frozen 0.79); Deep Mel 0.75 (frozen 0.73); Envelope 0.34 (frozen 0.36).
