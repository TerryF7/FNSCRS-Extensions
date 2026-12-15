# Running the seed-42 experiment

[Home](../README.md) · [Method](method.md) · [Sources and boundaries](sources.md)

## Choose an entry point

| Available inputs | What you can run |
| --- | --- |
| Python 3.12, PyTorch and NumPy | [Negative-weight example](../examples/negative_weights.py), ranking and protocol tests |
| Training dependencies, CPU | [Tiny Qwen restart check](../examples/tiny_qwen.py), full synthetic test suite |
| FNSCRS maps plus training and validation splits | `audit`, including alignment coverage and label counts |
| Above plus Qwen3.5-9B, an augmented PEFT adapter and BF16 hardware | Restart probes, B–E fine-tuning and validation lock |
| Completed lock and isolated test split | One test pass over distinct adapters and a paired report |

### Software

Run every command from the repository root in an isolated Python 3.12 environment. Install a suitable PyTorch 2.6.0 build for your hardware first. [requirements.txt](../requirements.txt) lists the tested dependency versions. The CPU example and tests require no network access once installed.

```bash
python -m pip install -r requirements.txt
export PYTHONHASHSEED=42 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2
python -m unittest discover -s tests -v
python -m tests.check_ddp
python -m fnscrs_extensions --help
```

The separate two-rank test needs local Gloo communication. On macOS, use `GLOO_SOCKET_IFNAME=lo0 python -m tests.check_ddp` if Gloo cannot select the loopback interface. The test covers an uneven final update, fresh worker processes, both replicas and an exact restart.

### Local files

Use the [pinned FNSCRS release](https://github.com/xu1110/FNSCRS/tree/4ce218f4a8ee5e8e059891c6a5ee714b03cb5f59) and [Qwen snapshot](https://huggingface.co/Qwen/Qwen3.5-9B/tree/c202236235762e1c871ad0ccb60c8ee5ba337b9a). Extract the splits from the `final_data/BARCOR，llama/` folder inside `final_data.rar`. Get the maps from `llama2/kg_data/<dataset>/`. Arrange the files as shown below, keeping their original bytes. [inputs.json](../fnscrs_extensions/inputs.json) records the data digests, row counts and model file fingerprints.

```text
assets/
├── model/                          Qwen snapshot with text config, template and all shards
├── inspired/
│   ├── data/
│   │   ├── entity2id.json
│   │   ├── item_ids.json
│   │   ├── train_data_processed.jsonl
│   │   ├── train_data_aug_gritlm_reward_model_old_50.jsonl
│   │   └── valid_data_processed.jsonl
│   ├── heldout/test_data_processed.jsonl
│   └── augmented/
│       ├── adapter_config.json
│       └── adapter_model.safetensors
└── redial/                         Same layout, with the ReDial augmented filename below
```

ReDial uses `train_data_aug_gritlm7b_reward_model_50.jsonl`. The `data` directory must exclude `test_data_processed.jsonl`. The `test` command alone accepts a held-out path. Keep all paths private and use a new `runs` folder per experiment.

**Adapter requirement.** The starting point is a validation-selected adapter trained on the corresponding augmented split with the same text classifier and ID mapping. Use PEFT task `SEQ_CLS`, LoRA rank 4, alpha 32, dropout 0.01, the explicit full module paths for `q_proj` and `v_proj` in all eight full-attention blocks, plus `score` as a saved module. The reference initialization used augmented epoch 8 on INSPIRED and epoch 2 on ReDial. The training script verifies the initial adapter hashes stay constant within a run. It cannot certify how an external adapter was trained.

## Procedure

These snippets use Bash arrays. Use a fresh shell for each dataset. Keep the same Git commit, input files, device count and workspace throughout the run. The CLI reads local weights only.

### 1. Audit the inputs

```bash
set -euo pipefail
export PYTHONHASHSEED=42 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2
name=inspired
data="assets/$name/data"
work="runs/$name"
model=assets/model
adapter="assets/$name/augmented"
python -m fnscrs_extensions audit "$name" --data "$data"
```

| Dataset | Training labels | Eligible turns | Unique joins | Missing / ambiguous | Validation rows / labels | Test rows / labels |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| INSPIRED | 1,404 | 1,281 | 1,281 | 0 / 0 | 200 / 164 | 174 / 161 |
| ReDial | 29,810 | 23,508 | 23,022 | 480 / 6 | 2,716 / 3,318 | 3,341 / 4,036 |

The test counts come from the pinned release manifest. The audit reads no test rows. The training join counts refer to turns with at least one eligible real label.

### 2. Verify a restart

Use one GPU for INSPIRED. The reference ReDial training used two GPUs on a single node. The CLI accepts either one or two GPUs, using the same effective batch of 16. Changing the device count can change optimization.

```bash
launcher=(python -m fnscrs_extensions)
if [[ "$name" == redial ]]; then
  launcher=(torchrun --standalone --nproc-per-node=2 --module fnscrs_extensions)
fi
train=("${launcher[@]}" train "$name" --data "$data" --work "$work" --model "$model" --adapter "$adapter")
"${train[@]}" --arm E --probe continuous
"${train[@]}" --arm E --probe split --until-epoch 1
"${train[@]}" --arm E --probe split --from-epoch 1
python -m fnscrs_extensions verify-probe --work "$work"
```

The probe uses 253 expanded training examples and 64 validation rows. Both paths take 32 updates. The split path stops after the first 16 and resumes in a fresh process. `verify-probe` checks the complete trainable state, optimizer, scheduler, random number generators, selected adapter, metrics and raw rankings for each epoch. A failure blocks formal training.

### 3. Fine-tune B–E

Each command below is independent. A failed stage leaves its files in place. Stop and inspect the run before proceeding.

```bash
"${train[@]}" --arm B
"${train[@]}" --arm C
"${train[@]}" --arm D
"${train[@]}" --arm E
```

For a planned split, replace the relevant training command with one invocation using `--until-epoch 2` followed by another using `--from-epoch 2`. The latter verifies the previous epoch receipt and each rank's state before loading. An unfinished epoch has no valid recovery receipt. Do not reuse a partial directory for a new experiment.

| Setting | INSPIRED | ReDial |
| --- | ---: | ---: |
| Maximum tokens, left truncation | 240 | 160 |
| Learning rate | 0.0001 | 0.0002 |
| Updates per epoch | 88 | 1,864 |
| Real-data epochs | 5 | 5 |
| Movie candidates | 1,096 | 6,576 |
| Classifier outputs | 4,713 | 24,630 |

The model uses the text chat template with thinking disabled. BF16 training uses micro-batches of two, AdamW with epsilon `1e-8` and weight decay 0.01, gradient clipping at 1.0, one warm-up epoch and linear decay. The loss has no KL term. The original trainer stays in evaluation mode after the first validation while still computing gradients. This implementation preserves that behavior for all arms.

### 4. Freeze validation choices

```bash
python -m fnscrs_extensions freeze "$name" --data "$data" --work "$work"
```

Inspect `LOCK.json` and `LOCK.sha256`. All 20 validation rankings are checked against the source rows and epoch receipts. The lock records the per-arm epoch, adapter hashes, every reranking grid point and paired validation contrasts. It binds the input manifest and source code to the run. See the [selection rule](method.md#selection-and-inference).

### 5. Evaluate once

Only after checking the validation lock, use one BF16 GPU for inference.

```bash
python -m fnscrs_extensions test "$name" --data "$data" --work "$work" --model "$model" \
  --test-file "assets/$name/heldout/test_data_processed.jsonl"
```

`evaluation/complete.json` contains B–F metrics, exclusive hits, paired intervals, raw ranking hashes and the validation lock fingerprint. Identical adapter files share an inference pass. F uses E's stored ranking. A is an archived historical result and has no inference command here. The output directory is single-use, including after partial inference.

Keep the original run directory for audit. It contains model artifacts, potentially sensitive rankings and hardware-dependent checkpoints. Share only reviewed aggregates.
