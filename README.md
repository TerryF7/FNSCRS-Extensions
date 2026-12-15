# FNSCRS-Extensions

Personalized movie recommendations from multi-turn conversations with **Qwen3.5-9B**.

[中文指南](docs/zh-CN.md) · [CPU demo](#try-it-on-a-cpu) · [Full results](docs/results.md)

This extension of FNSCRS explores two questions on ReDial and INSPIRED. When a turn has several valid recommendations, how should the model learn from them? When should earlier movie mentions change the ranking?

## How history changes the ranking

```mermaid
flowchart TD
    D["Dialogue so far"] --> Q["Qwen3.5-9B + LoRA"]
    D --> H["Previously mentioned movies"]
    Q --> P["Top 50 after history filtering"]
    H --> P
    H --> C["Look up movie pair counts"]
    T["Training dialogues only"] --> C
    P -->|"Scores and entropy"| R["Blend scores and rerank"]
    C -->|"Co-occurrence and support"| R
    R --> O["Top 10 recommendations"]
```

The reranker gives history more weight when the model is uncertain and the movies mentioned earlier appear often in training. Without supporting examples, it keeps the original order. It only reorders the first 50 candidates, so Recall@50 stays fixed and no extra model call is needed.

## Offline results

We evaluated Qwen3.5-9B at seed 42 on the original FNSCRS splits. After history filtering, the test sets contain **4,036 ReDial targets** and **161 INSPIRED targets**, matching [Table 1 of Xu et al. (2025)](https://aclanthology.org/2025.acl-long.758/). The scores below are our measurements. R@K means Recall@K in percent.

| Arm | ReDial R@1 | R@10 | R@50 | INSPIRED R@1 | R@10 | R@50 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A · FNSCRS + Qwen | 4.16 | 21.51 | 43.71 | 4.97 | 18.01 | 44.72 |
| B · Cross-entropy control | 4.09 | 22.10 | 44.15 | 8.07 | 27.95 | **47.20** |
| C · Mask other positives | 4.01 | 21.95 | 43.83 | 7.45 | **30.43** | 46.58 |
| D · Uniform weighting | 4.04 | 22.35 | 43.98 | **9.32** | 29.19 | **47.20** |
| E · Position weighting | 4.14 | 22.27 | **44.33** | **9.32** | 29.19 | **47.20** |
| F · Reranked E | **4.53** | **22.65** | **44.33** | **9.32** | 29.19 | **47.20** |

**Reranking (F − E)** increased top-ten hits on ReDial from 899 to 914, a net gain of 15. The gain was 0.37 percentage points (paired 95% interval [−0.28, +1.04]). On INSPIRED, validation selected zero strength, so E and F produced the same ranking.

**Training (E − B)** added seven top-ten hits on ReDial and two on INSPIRED. Both paired intervals include zero. See the [full results](docs/results.md) for counts, validation choices and uncertainty.

## Try it on a CPU

Run from the repository root with Python 3.12. Both demos use invented data and require no model or dataset download.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.6.0 numpy==1.26.4
python -m examples.movie_night
python -m examples.negative_weights
```

> **Guide** — What was the last movie you watched?
>
> **Viewer** — I just watched *Fog Over Alder Pier*. What should I watch next?

The model initially ranks *Birch Street Cafe* first. In 24 of 30 simulated training turns mentioning *Fog Over Alder Pier*, the next recommendation was *The Lighthouse Cipher*.

| Earlier movie | Model scores | First after reranking | Why |
| --- | --- | --- | --- |
| Fog Over Alder Pier | Close | The Lighthouse Cipher | Training pairs break a near tie |
| A Kite for June | Same close scores | Birch Street Cafe | No training history for this movie |
| Fog Over Alder Pier | Sharper | Birch Street Cafe | Lower entropy reduces the weight of history |

The second demo shows how masking another valid recommendation reduces its loss gradient from `0.3720` to `0.0000`.

## Experiment design

| Arm | What changes | Comparison |
| --- | --- | --- |
| A | FNSCRS adapted to Qwen3.5-9B, selected by validation Recall@50 | Historical baseline |
| B | Ordinary cross-entropy, selected by validation Recall@10 | Training control |
| C | Exclude other real positives from each softmax denominator | C − B |
| D | Also weight synthetic-only candidates by 0.5 | D − C |
| E | Weight synthetic-only candidates by position, keeping the same mean weight as D | E − D and **E − B** |
| F | Rerank the first 50 filtered candidates from E with training co-occurrences | F − E |

A follows the original validation Recall@50 rule. For B–E, we maximize validation Recall@10, then NDCG@10, and prefer the earlier epoch if both tie. F uses the same two metrics on E’s selected validation predictions and favors the smaller strength on ties.

A and B both use cross-entropy, so their gap cannot be credited to negative weighting. **E − B** compares training objectives under the same selection rule. **F − E** isolates reranking with fixed model scores.

See the [method notes](docs/method.md) for the loss, weighting formula and tie rules.

## Run with a local model

The [experiment guide](docs/experiments.md) starts at real-data fine-tuning. You need the FNSCRS splits, Qwen3.5-9B weights, an adapter already pretrained on augmented data and BF16-capable hardware.

### Check training and checkpoint recovery on CPU

Use a tiny, randomly initialized Qwen to test the pipeline without downloading weights.

```bash
python -m pip install -r requirements.txt
python -m fnscrs_extensions --help
python -m examples.tiny_qwen
python -m unittest discover -s tests -v
```

The example should report `"resume_exact": true` and `"weights_updated": true`.

## Scope and license

The scores come from the original research runs on previously used test splits. The local CLI uses the same FNSCRS movie catalogues and filtering rules. The repository excludes datasets, weights and individual predictions.

Original code and documentation use the [MIT License](LICENSE). See [sources and reuse](docs/sources.md) for upstream work and third-party terms.
