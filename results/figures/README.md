# Figures

Generated from the frozen results by `python -m ext.make_figures`. The earlier figures in results/ (step_zero.png, fig_readout.png, fig_lineups50.png, fig_difficulty_curves.png, fig_probes.png, attention_map.png) are unchanged.

## 01_framework.png

![01_framework.png](01_framework.png)

The whole project on one page: the paper's framework (A), our reproduction, Aim 1 and Aim 2 (B), and the results and outputs (C). A PDF version is alongside for printing.

## 02_lineup_construction.png

![02_lineup_construction.png](02_lineup_construction.png)

How a lineup is built, for one test clip. Every clip's loudness envelope (log broadband power, low-passed at 8 Hz) is compared by cosine similarity; the hard lineup takes the 49 most similar eligible clips (left, top 3 shown), the easy lineup uses all eligible clips (right, 3 random ones shown).

## 03_similarity_distributions.png

![03_similarity_distributions.png](03_similarity_distributions.png)

Hard lineups really are loudness-matched: similarity of each distractor's slow envelope to the heard clip, over all 181 test clips, for all eligible distractors and for the 49 in each hard lineup.

## 04_reference_readers.png

![04_reference_readers.png](04_reference_readers.png)

The reference readers behind p. Each curve is a simulated reader (true target plus Gaussian noise) at increasing accuracy; the model's p is its position between the loudness reader and its own whole-target reader at its own F_easy. The envelope model falls far below every loudness reader, which is why the readers are not validated.

## 05_reproduction_table2.png

![05_reproduction_table2.png](05_reproduction_table2.png)

Reproduction of the paper's Table 2 (Brennan column): top-10 accuracy over 190 test segments, our three seeds (mean ± SD, dots) against the paper (mean ± SD).

## 06_reproduction_table3.png

![06_reproduction_table3.png](06_reproduction_table3.png)

Reproduction of the paper's Table 3 (Brennan column): top-10 accuracy without each component. Nine of ten rows match; removing clamping costs less and varies more in ours.

## 07_training_curves.png

![07_training_curves.png](07_training_curves.png)

Training curves of the contrastive models: training and validation loss per epoch for three seeds each; dots mark the best validation epoch, the checkpoint kept (early stopping after 10 epochs without improvement).

## 08_aim1_ingredients.png

![08_aim1_ingredients.png](08_aim1_ingredients.png)

Aim 1, the three credited ingredients on Brennan: without the contrastive loss decoding is at chance; richer speech targets decode better (envelope < Deep Mel < wav2vec); removing the subject layer costs 7.6 points. Bars: mean ± SD over three seeds (dots).

## 09_probes.png

![09_probes.png](09_probes.png)

Aim 1 probes on the trained wav2vec model (seed 1), at test time only: replacing each participant's subject layer costs far more than removing any scalp region from the spatial attention, and no region costs more than random patches of the same size. Intervals: two-way bootstrap 95%.

## 10_scalp_regions.png

![10_scalp_regions.png](10_scalp_regions.png)

The 60 EEG sensors in the attention module's own layout, coloured by the trained model's mean spatial attention weight, with the five regions removed in the probe and the centres of the 20 random patches.

## 11_per_participant_accuracy.png

![11_per_participant_accuracy.png](11_per_participant_accuracy.png)

Paper-style top-10 accuracy for each of the 33 participants (ranking among the 181 test clips), averaged over three seeds; lines mark the medians.

## 12_per_participant_easy_hard.png

![12_per_participant_easy_hard.png](12_per_participant_easy_hard.png)

Every participant loses accuracy on loudness-matched lineups: each dot is one participant's F on easy (x) against hard (y) lineups, averaged over three seeds. The dashed line is no loss; dotted lines mark chance.

## 13_position_p_forest.png

![13_position_p_forest.png](13_position_p_forest.png)

Position p with 95% intervals, per seed and pooled, against the committed zones. Seeds vary a lot; the pooled wav2vec interval spans the loudness-driven and mixed zones, Deep Mel's lies in the loudness-driven zone. The zones rest on reference readers that failed their check.

## 14_anchor_check.png

![14_anchor_check.png](14_anchor_check.png)

The committed validation check: a trained envelope decoder should retain as much as a simulated loudness reader of the same accuracy. It retains far less in every loudness space tested, so the simulated readers are too forgiving.

## 15_shuffled_control.png

![15_shuffled_control.png](15_shuffled_control.png)

Post-freeze check of the shuffled control (seed 1): an unrelated test clip should beat half of the distractors. For wav2vec it beats more of the non-test clips but exactly half of the other test clips, and its targets alone show the same clustering; retention is barely affected.

## 16_example_lineups.png

![16_example_lineups.png](16_example_lineups.png)

What the decoder chooses: for one test clip, the eight most probable of 50 candidates under the wav2vec model (seed 1), for a well-decoded and a median participant, with random or loudness-matched distractors. Labels are the words in each 3 s clip.

