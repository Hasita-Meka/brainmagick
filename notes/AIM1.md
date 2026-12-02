# Aim 1: why the framework works on Brennan EEG

Frozen on 2026-12-02 (tag `probes-frozen`). Training ablations: three seeds each, top-10 over the 190 test clips from the repo's run_eval_probs (mean +/- SD). Probes: evaluation only, on wav2vec seed 1 (4395629c), run after the lineup freeze; numbers from results/probes.json. F_easy is the share of all eligible distractors beaten (chance 0.5); intervals are two-way bootstrap 95% intervals over participants and clips; Wilcoxon signed-rank tests compare per-participant means with the model's own scores.

## Summary

| Ingredient | The paper's evidence on Brennan | Our test | Result |
| --- | --- | --- | --- |
| Contrastive loss | Mel target: 6.0% with regression, 8.0% contrastive (Table 2) | wav2vec target trained with a regression loss | 5.26 +/- 0.01% (chance 5.26%), against 28.2 +/- 2.5% contrastive |
| Pretrained speech representation | Deep Mel 24.7%, wav2vec 25.7% (Table 2) | Envelope, Deep Mel and wav2vec targets | 10.7 +/- 1.9%, 21.2 +/- 2.7% and 28.2 +/- 2.5% |
| One network with a subject layer | 25.7% falls to 20.2% without it (Table 3) | Training without it; swapping trained layers between participants | Without it 20.6 +/- 2.1%. Swap on seed 1 (own 28.9%): another participant's layer 15.9%, the mean layer 21.1% |
| Decoding comes from brain responses | Brennan's attention map is the one the paper calls not auditory (Fig. A.3) | Five scalp regions removed from the attention, against 20 random patches | Drops of 0.005 to 0.011 in F_easy; for every region at least 25% of random patches drop as much |

## Subject-layer swap

- Own subject layer: F_easy 0.777, F_hard 0.718, top-10 28.9%.
- Another participant's layer (five shuffles with no fixed points, averaged per window): drop in F_easy 0.099 [0.078, 0.123], Wilcoxon p 2e-09; drop in F_hard 0.075 [0.053, 0.100]; top-10 15.9%.
- The average of the trained layers: drop in F_easy 0.050 [0.029, 0.073], Wilcoxon p 2e-05; drop in F_hard 0.042 [0.020, 0.064]; top-10 21.1%.
- Reading: with another participant's layer the model loses about 36% of its above-chance easy margin, and the average layer about 18%. On Brennan the trained per-participant layer carries participant-specific information that the shared network relies on, even with a standard cap. The swap shows what the trained model uses, not what training without the layer would reach; that is the ablation (20.6 +/- 2.1%).

## Scalp regions

Channels are numbered 1-61 (60 with layout positions). Positions are the attention module's own: MNE's 2D layout scaled to [0, 1], front of the head at the top. Each region is a disc of radius 0.2, the same as training-time spatial dropout; centres as in ext/probes.py. Random patches are centred on 20 randomly chosen sensors (seed 0).

| Region | Sensors removed | Drop in F_easy | Wilcoxon p | Drop in F_hard | Top-10 | Random patches dropping as much |
| --- | --- | --- | --- | --- | --- | --- |
| frontopolar (8, 9, 19, 20, 21, 34, 35, 36, 50) | 9 | 0.010 [0.003, 0.017] | 0.0031 | 0.008 [0.001, 0.016] | 25.9% | 25% |
| fronto central (1, 2, 3, 7, 8, 9, 19) | 7 | 0.005 [-0.000, 0.010] | 0.068 | 0.004 [-0.001, 0.009] | 27.6% | 40% |
| left temporal (17, 30, 31, 32, 46, 47, 59, 60) | 8 | 0.011 [0.003, 0.019] | 0.0093 | 0.009 [0.001, 0.018] | 26.9% | 25% |
| right temporal (11, 23, 24, 25, 39, 40, 52, 53) | 8 | 0.005 [-0.001, 0.010] | 0.011 | 0.003 [-0.003, 0.008] | 27.4% | 40% |
| occipital (14, 27, 28, 42, 43, 44, 56) | 7 | 0.005 [0.001, 0.009] | 0.01 | 0.005 [0.000, 0.010] | 28.0% | 35% |

Random patches: n 20, mean drop 0.005, range -0.002 to 0.019.

- Reading: removing any one region costs at most 4% of the easy margin, no more than patches of similar size placed at random, so the decoding does not hinge on a single scalp region. Frontopolar sensors, nearest the eyes, are not singled out.
- Limits: training-time spatial dropout taught the model to cope with losing any disc of this size, and EEG spreads eye and muscle signals across many sensors. A single-region removal therefore tests reliance on a region, not the source of the signal, and does not rule out eye or muscle contributions. The frontopolar and fronto-central discs share sensors 8, 9 and 19.
- The attention map (results/attention_map.png) is to be set beside Fig. A.3.
