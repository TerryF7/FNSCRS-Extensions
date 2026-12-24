# Sources and scope

[Home](../README.md) · [Method](method.md) · [Experiment guide](experiments.md)

## Research lineage

- Haozhe Xu, Xiaohua Wang, Changze Lv and Xiaoqing Zheng. [*Beyond Single Labels: Improving Conversational Recommendation through LLM-Powered Data Augmentation*](https://aclanthology.org/2025.acl-long.758/). ACL 2025. The [pinned FNSCRS repository](https://github.com/xu1110/FNSCRS/tree/4ce218f4a8ee5e8e059891c6a5ee714b03cb5f59) supplies the processed splits, augmented lists and entity mappings. This project changes the backbone, chat formatting and classification integration.
- Nilesh Gupta et al. [*Dual-Encoders for Extreme Multi-Label Classification*](https://proceedings.iclr.cc/paper_files/paper/2024/hash/e97d1081481a4017df96b51be31001d3-Abstract-Conference.html). ICLR 2024. The treatment of other positives in arm C follows [Eq. 5](https://proceedings.iclr.cc/paper_files/paper/2024/file/e97d1081481a4017df96b51be31001d3-Paper-Conference.pdf#page=5). Arms D and E study synthetic-only negatives in this conversational recommendation setting.
- Badrul Sarwar, George Karypis, Joseph A. Konstan and John Riedl. [*Item-Based Collaborative Filtering Recommendation Algorithms*](https://doi.org/10.1145/371920.372071). WWW 2001, pp. 285–295. This work provides background on using item relationships for recommendation. The [directed pair counts and adaptive blend](method.md#optional-history-reranking) in F are specific to this project.

## Model and software

[Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B/tree/c202236235762e1c871ad0ccb60c8ee5ba337b9a) provides the local text backbone and chat template. Training uses [PyTorch](https://github.com/pytorch/pytorch), [Transformers](https://github.com/huggingface/transformers), [PEFT](https://github.com/huggingface/peft) and [Accelerate](https://github.com/huggingface/accelerate).

## What is included

This repository contains the experiment-specific training objective, reranker, a portable training loop, native scoring and validation selection. The core [method module](../fnscrs_extensions/method.py) is byte-identical to the module used in the research runs. Its SHA-256 is `7b3dc50c28dd0a8f84ccaaa32579b4d04d9a2582f74ecb30722978024da8078c`.

This implementation replaces the original launcher, dataset wrappers and metric integration. It uses ordinary eager execution, separate state files and a local adapter directory. The research environment also used CUDA Graph acceleration. Exact GPU results can depend on the initialization, execution backend, library builds and device count.

## External materials

Obtain the original data and model files separately from their maintainers. Check the applicable terms for FNSCRS, ReDial, INSPIRED and the model before use or redistribution. No third-party dataset, original paper, model checkpoint, training dialogue, prediction record or upstream source tree is bundled here.

The research team's initial augmented adapters are external inputs. A compatible adapter from another run defines a new experiment. Report its provenance and the selection rule used to choose it.
