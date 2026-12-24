# Conversational recommendation results

[Home](../README.md) · [Method](method.md) · [Run the experiment](experiments.md) · [Numerical results](../results/seed42.json)

**The primary comparison at seed 42, E − B, is inconclusive on both datasets.** Position-weighted training recovered two additional top-10 hits on INSPIRED and seven on ReDial, net of losses. Both Recall@10 intervals include zero. In the separate reranking comparison (F − E), ReDial NDCG@10 rose by 0.37 percentage points, with an unadjusted 95% interval of [+0.01, +0.72].

These are results from the original Qwen3.5-9B research runs. The [portable implementation](sources.md#what-is-included) was checked on CPU with synthetic examples and the original training and validation manifests. It has not been used to rerun the full 9B study. Both test splits were used in earlier research. This extension locked the validation choices before running its test passes.

## Native test results

All runs use seed 42 and the original FNSCRS movie catalogues. The test denominators match [Table 1 of the paper](https://aclanthology.org/2025.acl-long.758/). We report the paper’s offline Recall@1, Recall@10 and Recall@50, plus NDCG@10 to describe ranking quality within the top ten.

**Qwen alone** trains on real dialogues only. **A** adapts FNSCRS to Qwen3.5-9B. It retains augmented pretraining, real-data fine-tuning with ordinary cross-entropy and validation Recall@50 selection. The Qwen adaptation includes the [chat template and classifier](sources.md#research-lineage). B is the control for the new training objectives.

R denotes Recall and N denotes per-target NDCG, both in percent. Δ shows each arm's Recall@10 minus A's in percentage points, calculated before rounding. This is a descriptive comparison across runs. See the [arm definitions](method.md#experiment-design).

| Dataset | Arm | R@1 | R@10 | N@10 | R@50 | Δ R@10 vs A (pp) | Hits @1 / @10 / @50 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| INSPIRED | Qwen (real data only) | 3.11 | 17.39 | 10.02 | 32.30 | −0.62 | 5 / 28 / 52 |
| INSPIRED | A · FNSCRS + Qwen | 4.97 | 18.01 | 10.22 | 44.72 | — | 8 / 29 / 72 |
| INSPIRED | B · Cross-entropy | 8.07 | 27.95 | 17.24 | 47.20 | +9.94 | 13 / 45 / 76 |
| INSPIRED | C · Mask other positives | 7.45 | 30.43 | 17.96 | 46.58 | +12.42 | 12 / 49 / 75 |
| INSPIRED | D · Uniform weighting | 9.32 | 29.19 | 18.01 | 47.20 | +11.18 | 15 / 47 / 76 |
| INSPIRED | E · Position weighting | 9.32 | 29.19 | 17.87 | 47.20 | +11.18 | 15 / 47 / 76 |
| INSPIRED | F · Reranked E | 9.32 | 29.19 | 17.87 | 47.20 | +11.18 | 15 / 47 / 76 |
| ReDial | Qwen (real data only) | 3.32 | 19.75 | 10.33 | 41.43 | −1.76 | 134 / 797 / 1672 |
| ReDial | A · FNSCRS + Qwen | 4.16 | 21.51 | 11.51 | 43.71 | — | 168 / 868 / 1764 |
| ReDial | B · Cross-entropy | 4.09 | 22.10 | 11.70 | 44.15 | +0.59 | 165 / 892 / 1782 |
| ReDial | C · Mask other positives | 4.01 | 21.95 | 11.61 | 43.83 | +0.45 | 162 / 886 / 1769 |
| ReDial | D · Uniform weighting | 4.04 | 22.35 | 11.85 | 43.98 | +0.84 | 163 / 902 / 1775 |
| ReDial | E · Position weighting | 4.14 | 22.27 | 11.93 | 44.33 | +0.77 | 167 / 899 / 1789 |
| ReDial | F · Reranked E | 4.53 | 22.65 | 12.29 | 44.33 | +1.14 | 183 / 914 / 1789 |

- **INSPIRED** has 1,096 candidates and 174 test rows. Of 195 labels, 34 occurred in the history. The remaining 161 occurrences come from 144 turns in 81 dialogues. C has the most top-10 hits on this split. The validation rule chose zero reranking strength, so E and F coincide.
- **ReDial** has 6,576 candidates and 3,341 test rows. Of 4,499 labels, 463 occurred in the history. The remaining 4,036 occurrences come from 3,102 turns in 1,313 dialogues. F changed the membership or order of the top ten on 2,823 rows, with 98 new hits and 83 lost hits relative to E.
- **Counting** starts from the raw top 100 movies, then removes history items. Repeated real labels count separately. Mapped non-catalogue labels stay in the denominator. A miss contributes zero. Missing, duplicate or misaligned prediction rows stop verification. No failed rows were removed from these comparisons.

### Interpreting A

The real-data-only rows come from the original seed-42 baseline test logs after history filtering. Both this baseline and A select by validation Recall@50. Augmented pretraining added one top-ten hit on INSPIRED and 71 on ReDial. The [archived aggregates](../results/seed42.json) cover A–F only.

F gained 18 top-10 hits over A on INSPIRED and 46 on ReDial. Only **F − E** isolates reranking with fixed weights. It accounts for zero and 15 net hits respectively. We did not apply the reranker directly to A.

The difference between A and B illustrates why the choice of control matters. Both use ordinary cross-entropy. On INSPIRED, A's adapter matches B's first epoch exactly, but the Recall@10 rule selects epoch 3 for B, adding 16 top-10 hits. On ReDial, A and B both select epoch 2, but their weights differ. B gains 24 hits over A before any change to the loss.

## Paired differences

Differences are percentage points, computed before rounding the displayed scores. Exclusive hits count labels hit only by the left or right arm at rank 10 or better. Brackets give percentile intervals from 10,000 paired dialogue resamples with seed 20261202. The same draws are used for every arm. A is excluded from these comparisons.

| Dataset | Contrast | Exclusive hits, left / right | Δ R@10 [95% interval] | Δ N@10 [95% interval] |
| --- | --- | ---: | ---: | ---: |
| INSPIRED | E − B | 3 / 1 | +1.24 [−1.13, +3.85] | +0.63 [−1.35, +2.42] |
| INSPIRED | C − B | 5 / 1 | +2.48 [0.00, +5.77] | +0.71 [−0.90, +2.36] |
| INSPIRED | D − C | 0 / 2 | −1.24 [−3.33, 0.00] | +0.05 [−0.95, +1.08] |
| INSPIRED | E − D | 0 / 0 | 0.00 [0.00, 0.00] | −0.14 [−0.81, +0.54] |
| INSPIRED | F − E | 0 / 0 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| ReDial | E − B | 70 / 63 | +0.17 [−0.38, +0.73] | +0.22 [−0.06, +0.51] |
| ReDial | C − B | 48 / 54 | −0.15 [−0.64, +0.34] | −0.10 [−0.30, +0.12] |
| ReDial | D − C | 72 / 56 | +0.40 [−0.15, +0.94] | +0.24 [−0.01, +0.48] |
| ReDial | E − D | 45 / 48 | −0.07 [−0.52, +0.38] | +0.08 [−0.14, +0.30] |
| ReDial | F − E | 98 / 83 | +0.37 [−0.28, +1.04] | +0.37 [+0.01, +0.72] |

**Position versus uniform weighting.** E and D hit the same INSPIRED targets at 10. On ReDial, E lost three net hits relative to D. The observed changes do not establish that position improves on uniform weighting.

**Reranking.** On ReDial, F gained 15 net hits over E. Its Recall@10 interval includes zero. The NDCG@10 interval narrowly excludes zero in a secondary comparison. These intervals have no multiplicity correction and do not capture training variability or the uncertainty introduced by validation selection. An independent replication would be useful before treating this as a reliable gain.

## Validation trace

B–E each start from the same dataset-specific augmented adapter. The selection rule maximizes validation hits@10, then NDCG@10, then prefers the earliest epoch. Bold counts identify the selected epoch. INSPIRED has 164 validation targets and ReDial has 3,318.

| Dataset | Arm | Hits@10, epochs 1–5 | Selected epoch | R@10 (%) | N@10 (%) |
| --- | --- | --- | ---: | ---: | ---: |
| INSPIRED | B | 21 / 29 / **41** / 40 / 40 | 3 | 25.00 | 14.71 |
| INSPIRED | C | 21 / 26 / 41 / 41 / **41** | 5 | 25.00 | 15.94 |
| INSPIRED | D | 24 / 28 / 40 / **40** / 40 | 4 | 24.39 | 15.50 |
| INSPIRED | E | 24 / 28 / 39 / **40** / 38 | 4 | 24.39 | 15.35 |
| ReDial | B | 761 / **852** / 826 / 775 / 756 | 2 | 25.68 | 13.99 |
| ReDial | C | 762 / **862** / 822 / 767 / 741 | 2 | 25.98 | 14.10 |
| ReDial | D | 785 / **861** / 819 / 779 / 745 | 2 | 25.95 | 14.12 |
| ReDial | E | 774 / **853** / 817 / 776 / 747 | 2 | 25.71 | 14.12 |

The reranker uses only E's selected validation rankings. Ties favor the smaller strength. Values below are validation hits@10.

| Dataset | 0 | 0.10 | 0.25 | 0.50 | Selected strength |
| --- | ---: | ---: | ---: | ---: | ---: |
| INSPIRED | 40 | 39 | 39 | 39 | 0 |
| ReDial | 853 | 857 | 861 | 887 | 0.50 |

The [numerical summary](../results/seed42.json) includes per-epoch NDCG, the validation grid, selected and held-out metrics and all five planned contrasts. [Result checks](../tests/test_results.py) verify selection, counts and differences from the aggregates. Recomputing the raw rankings and bootstrap intervals requires the underlying outputs, which are excluded from the repository.
