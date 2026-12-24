# What counts as a negative?

[Home](../README.md) · [Experiment guide](experiments.md) · [References](sources.md)

## Experiment design

The real-data-only Qwen baseline and A use validation Recall@50. B–E start from the same augmented adapter within each dataset and use validation Recall@10. F reuses the selected E checkpoint.

| Arm | What changes | Comparison |
| --- | --- | --- |
| A | Pretrain on the FNSCRS augmented split, then fine-tune on real dialogues | A vs. real-data-only Qwen |
| B | Fine-tune again with ordinary cross-entropy under the new selection rule | Control for C–E |
| C | Exclude other correct labels in the same turn from the softmax denominator | C − B |
| D | Keep C’s mask and give synthetic-only candidates weight 0.5 | D − C |
| E | Keep C’s mask and vary the weights by position while preserving D’s mean | E − D for position, E − B for the full training change |
| F | Rerank E’s first 50 eligible candidates using movie pairs from the training split | F − E |

## One training example per real label

We start from the second stage of [Xu et al. (2025), §3.2](https://aclanthology.org/2025.acl-long.758.pdf#page=4). The model has already trained on the authors’ augmented data. During fine-tuning on real dialogues, D and E reuse the augmented lists to adjust negative weights.

Suppose the user has already discussed movie H. The current response recommends A and B. The matching augmented list contains H, B, C, D, E and C again. For the training example whose target is A, the extra list is C, D, E, in that order.

| Arm | A, the target | B, also correct | C | D | E | Other entities, including H |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| B | 1 | 1 | 1 | 1 | 1 | 1 |
| C | 1 | 0 | 1 | 1 | 1 | 1 |
| D | 1 | 0 | 0.5 | 0.5 | 0.5 | 1 |
| E | 1 | 0 | 0.25 | 0.5 | 0.75 | 1 |

The letters in the first column identify experimental arms. The other columns are entity weights. History items cannot become training targets or synthetic extras. They remain ordinary competitors in the full-entity training denominator.

### Joining the two training files

The augmented file lacks dialogue and turn identifiers. [`training_turns`](../fnscrs_extensions/method.py) joins by the **complete ordered context and ordered entity-name sequence**, before tokenization. Both sides must be unique. A missing or ambiguous match leaves D and E with the same corrections as C.

1. Map known entity names to IDs. Keep each occurrence of every real label outside the mapped history.
2. Remove history items, all real positives and non-movie IDs from the synthetic list. Deduplicate extras in order of first occurrence.
3. Expand a real turn into one example per remaining real label occurrence. Synthetic items never become targets during this stage.

Repeated real targets retain their multiplicity. A mapped real target outside the movie catalogue still counts. The mapper drops unknown names. The implementation never consults a later turn to construct an example.

## Weighted softmax

With target $y$, entity logits $z$ and weights $w$, the loss for one example is

$$
\mathcal L_y = -z_y + \log\!\left(\sum_j w_j \exp(z_j)\right), \qquad w_y = 1.
$$

[`log_weights` and `weighted_loss`](../fnscrs_extensions/method.py) add sparse log-weights to a copy of the logits before cross-entropy. A weight of zero removes a competitor from the denominator. The gradient for another real positive is then zero. This follows the [decoupled softmax of Gupta et al., Eq. 5](https://proceedings.iclr.cc/paper_files/paper/2024/file/e97d1081481a4017df96b51be31001d3-Paper-Conference.pdf#page=5).

Arm E assigns 0.25 to the first half and 0.75 to the second half of the filtered extras. An odd middle item receives 0.5, including a singleton. D and E have the same arithmetic mean weight on any nonempty list. Their total contribution to the loss can differ because logits vary. The position hypothesis is that earlier extras may deserve a smaller negative gradient. List order is a weak proxy for relevance.

### CPU example: gradients

Run `python -m examples.negative_weights` to inspect a synthetic turn with two correct labels and two extra candidates. Each value below is the loss gradient with respect to a candidate’s logit. A positive gradient pushes the logit down under gradient descent.

| Arm | Other correct label | First extra | Last extra |
| --- | ---: | ---: | ---: |
| B | 0.3720 | 0.3720 | 0.0185 |
| C | 0.0000 | 0.5923 | 0.0295 |
| D | 0.0000 | 0.4298 | 0.0214 |
| E | 0.0000 | 0.2700 | 0.0403 |

C removes the penalty on the other correct label. Relative to D, E reduces the penalty on the first extra and increases it on the last. The two extras start with different logits, so the weights alone cannot predict the gradient magnitudes.

### Why test position?

The [training audit](../fnscrs_extensions/data.py) counts how many movies among the first five and last five extras are recommended in a later turn of the same training dialogue. It includes turns with real labels, at least ten extras and at least one later catalogue target outside the current gold set. Counts below are sums of set-intersection sizes, so a turn can contribute multiple matches.

| Training split | Eligible turns | First five matches | Last five matches |
| --- | ---: | ---: | ---: |
| INSPIRED | 309 | 42 | 22 |
| ReDial | 10,545 | 1,064 | 703 |

This descriptive check motivates an ablation. It cannot establish that an earlier candidate is better for the current turn. Only the audit looks ahead. Neither the loss nor the reranker uses future labels as features.

## Optional history reranking

[Sarwar et al. (2001)](https://doi.org/10.1145/371920.372071) describe how item relationships can support recommendations. In F, we distinguish earlier mentions from later recommendations and use history support and prediction entropy to set the mixing weight.

[`Collaborative`](../fnscrs_extensions/method.py) fits a directed table on real training turns with at least one eligible catalogue target. Each distinct history movie and each distinct target movie contribute at most once per turn. For history movie $h$ and candidate $i$, let $n_h$ be history support, $n_i$ target frequency and $n_{hi}$ the pair count. With $H$ the set of supported history movies, the collaborative score is

$$
c_i = \sum_{h \in H} \frac{n_{hi}}{\sqrt{(n_h+10)(n_i+10)}}.
$$

Start with the model's 100 highest-scoring movies and remove history items. Rerank only the first $m = \min(50, \text{remaining length})$. For this prefix, compute $p = \mathrm{softmax}(z)$ and

$$
\alpha = \lambda
\left(1-\prod_{h\in H}\frac{10}{10+n_h}\right)
\frac{-\sum_i p_i\log p_i}{\log m}.
$$

The final score is $(1-\alpha)\,\mathrm{minmax}(z_i)+\alpha\,\mathrm{minmax}(c_i)$, using separate prefix ranges. Constant model logits map to zero. Keep the original order for fewer than two candidates, no supported history, constant collaborative scores or zero strength. Ties preserve the input order. The first 50 members and the entire suffix are unchanged, so F and E always have equal Recall@50.

### CPU example: changing the top pick

Run `python -m examples.movie_night` to compare three fictional conversations. *Birch Street Cafe* starts in first place. In 24 of 30 synthetic turns mentioning *Fog Over Alder Pier*, the next recommendation is *The Lighthouse Cipher*.

| Earlier film | Model logits | First after reranking | Explanation |
| --- | --- | --- | --- |
| Fog Over Alder Pier | 0.5, 0.4, 0 | The Lighthouse Cipher | The pair counts break a near tie. |
| A Kite for June | 0.5, 0.4, 0 | Birch Street Cafe | The training set has no matching history. |
| Fog Over Alder Pier | 10, 8, 0 | Birch Street Cafe | Scaling the logits by 20 preserves their min–max scores but lowers entropy and the weight of history. |

## Selection and inference

[Validation replay](../fnscrs_extensions/evaluation.py) checks every stored validation row and score for all five epochs of B–E. On a fixed denominator, maximize hits@10, then NDCG@10, then prefer the earlier epoch. Search $\lambda \in \{0,0.10,0.25,0.50\}$ only on the selected E validation scores, using the same two metrics and breaking ties toward smaller strength. Zero exactly recovers E.

The [native metric](../fnscrs_extensions/scoring.py) counts individual eligible label occurrences. A hit at rank $r\le k$ contributes 1 to Recall@$k$ and $1/\log_2(1+r)$ to NDCG@$k$. Misses contribute zero. A history-filtered list is never refilled beyond the raw top 100. A turn with no eligible target is retained for row checks and contributes zero labels.

The [paired comparison](../fnscrs_extensions/paired.py) samples whole dialogues with replacement 10,000 times using NumPy seed 20261202. Every arm shares the draws. Divide the sum of per-target contributions by the number of targets in each draw. Report the 2.5th and 97.5th percentiles of the paired changes in percentage points. These intervals describe variation across the observed dialogues. They omit training-seed uncertainty and use no adjustment for multiple comparisons.
