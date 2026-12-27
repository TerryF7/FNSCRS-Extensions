# FNSCRS-Extensions

[简体中文](docs/zh-CN.md) · [Method](docs/method.md) · [Full results](docs/results.md) · [Experiment guide](docs/experiments.md)

Many films may suit a viewer, but a recorded reply names only a few. We study two extensions to FNSCRS [1] for conversational movie recommendation.

- **Position-aware negative weighting (E).** During fine-tuning, penalize plausible alternatives less when they appear earlier in the augmented list.
- **Adaptive history reranking (F).** When the model is uncertain, favor films often recommended after the same movie mentions in training dialogues.

## Model architecture

![Training masks other correct labels and weights synthetic-only negatives by position. Inference combines model and movie pair scores to rerank the top 50 and return 10 films.](docs/architecture.svg)

**(a)** E masks other correct labels [2] and downweights candidates found only in the augmented list. **(b)** F blends model scores *z* and collaborative scores *c* [3] using prediction entropy *H*, history support *R* and validation strength *λ*. It preserves Recall@50 without another model call.

## Experimental results

We evaluated **Qwen3.5-9B** at seed 42 on the original FNSCRS test splits. After history filtering, ReDial has **4,036** targets and INSPIRED **161**. R and N denote Recall and NDCG in percent. Bold marks the best score in each column, including ties.

| Method | ReDial R@1 | R@10 | N@10 | INSPIRED R@1 | R@10 | N@10 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3.5-9B (real data only) | 3.32 | 19.75 | 10.33 | 3.11 | 17.39 | 10.02 |
| A · FNSCRS [1] (val R@50) | 4.16 | 21.51 | 11.51 | 4.97 | 18.01 | 10.22 |
| B · FNSCRS control (val R@10) | 4.09 | 22.10 | 11.70 | 8.07 | 27.95 | 17.24 |
| C · Positive masking [2] | 4.01 | 21.95 | 11.61 | 7.45 | **30.43** | 17.96 |
| D · Uniform weighting | 4.04 | 22.35 | 11.85 | **9.32** | 29.19 | **18.01** |
| E · Position weighting (ours) | 4.14 | 22.27 | 11.93 | **9.32** | 29.19 | 17.87 |
| F · Adaptive reranking (ours) | **4.53** | **22.65** | **12.29** | **9.32** | 29.19 | 17.87 |

**Checkpoint selection.** Qwen alone and the FNSCRS reproduction (A) use validation R@50. B–E use validation R@10 for final checkpoint selection. F reuses E’s checkpoint. **B is the baseline for algorithm gains.** A and B use the same cross-entropy loss in separate runs with different selection rules. We exclude the R@10 difference between them (B − A, +0.59 percentage points on ReDial and +9.94 on INSPIRED) from algorithm gains.

### Key findings

- **Full method (F − B).** R@10 rose by **0.55 percentage points on ReDial** (22 net hits) and **1.24 points on INSPIRED** (two net hits). We compute differences before rounding.
- **Training (E − B).** Positive masking and position weighting together raised R@10 by 0.17 points on ReDial and 1.24 on INSPIRED. Both 95% intervals include zero. At the same mean weight, position weighting yielded three fewer top-ten hits than uniform weighting on ReDial and tied on INSPIRED (E − D).
- **Inference (F − E).** With the checkpoint fixed, reranking added 15 net top-ten hits on ReDial (+0.37 points in R@10). The R@10 interval includes zero. NDCG@10 rose by 0.37 points (unadjusted paired 95% interval [+0.01, +0.72]). On INSPIRED, validation selected zero reranking strength, leaving the ranking unchanged.

## Quick start

From the repository root, run both CPU demos with Python 3.12. They use fictional data and require no model downloads.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.6.0 numpy==1.26.4
python -m examples.movie_night
python -m examples.negative_weights
```

In the first demo, *The Lighthouse Cipher* follows *Fog Over Alder Pier* in 24 of 30 simulated training turns. That history breaks a near tie.

```text
Before reranking            After reranking
1. Birch Street Cafe        1. The Lighthouse Cipher ↑
2. The Lighthouse Cipher    2. Birch Street Cafe     ↓
3. Paper Comets             3. Paper Comets
```

## Reproducibility

**CPU checks.** A tiny, randomly initialized Qwen tests training and checkpoint recovery. Expect both `resume_exact` and `weights_updated` to be `true`.

```bash
python -m pip install -r requirements.txt
python -m examples.tiny_qwen
python -m unittest discover -s tests -v
```

**Full experiment.** The CLI starts at real-data fine-tuning. It requires FNSCRS data, Qwen3.5-9B weights, a pretrained adapter from the augmented split and BF16 hardware. The scores above come from the original research runs on previously used test splits. We verified the portable implementation on CPU with synthetic data.

## References

1. Xu et al. (ACL 2025). [Beyond Single Labels: Improving Conversational Recommendation through LLM-Powered Data Augmentation](https://aclanthology.org/2025.acl-long.758/). Two-stage training (§3.2).
2. Gupta et al. (ICLR 2024). [Dual-Encoders for Extreme Multi-label Classification](https://proceedings.iclr.cc/paper_files/paper/2024/file/e97d1081481a4017df96b51be31001d3-Paper-Conference.pdf#page=5). Decoupled Softmax (Eq. 5).
3. Sarwar et al. (WWW 2001). [Item-Based Collaborative Filtering Recommendation Algorithms](https://doi.org/10.1145/371920.372071). Background on item-based filtering.

## License

The MIT License covers the original code and documentation. Datasets and model weights retain their own terms.
