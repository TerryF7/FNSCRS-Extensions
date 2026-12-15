"""Load the local Qwen text classifier and verify the trainable LoRA projections."""

from transformers import AutoTokenizer, Qwen3_5ForSequenceClassification, Qwen3_5TextConfig


def load_tokenizer(path):
    tokenizer = AutoTokenizer.from_pretrained(
        path, local_files_only=True, padding_side="right", truncation_side="left"
    )
    if tokenizer.pad_token_id is None or tokenizer.pad_token_id == tokenizer.eos_token_id:
        raise ValueError("Qwen requires a distinct tokenizer padding token")
    return tokenizer


def load_classifier(path, tokenizer, num_labels, dtype, device="cuda:0"):
    config = Qwen3_5TextConfig.from_pretrained(path, local_files_only=True)
    config.num_labels = num_labels
    config.pad_token_id = tokenizer.pad_token_id
    config.problem_type = "single_label_classification"
    config.use_cache = False
    model, info = Qwen3_5ForSequenceClassification.from_pretrained(
        path,
        config=config,
        local_files_only=True,
        dtype=dtype,
        device_map=device,
        use_safetensors=True,
        attn_implementation="eager",
        output_loading_info=True,
    )
    unused_weights = ("lm_head.", "model.visual.", "mtp.")
    unexpected = [key for key in info["unexpected_keys"] if not key.startswith(unused_weights)]
    if set(info["missing_keys"]) != {"score.weight"} or unexpected or info["mismatched_keys"]:
        raise ValueError(f"Unexpected Qwen checkpoint loading result: {info}")
    return model


def lora_targets(model):
    names = dict(model.named_modules())
    targets = [
        f"model.layers.{index}.self_attn.{projection}"
        for index, kind in enumerate(model.config.layer_types)
        if kind == "full_attention"
        for projection in ("q_proj", "v_proj")
    ]
    if not targets or any(name not in names for name in targets):
        raise ValueError("Qwen full-attention projections do not match the LoRA target list")
    return targets


def audit_trainable(model):
    parameters = {name: param for name, param in model.named_parameters() if param.requires_grad}
    target_count = len(lora_targets(model.get_base_model()))
    lora = [param for name, param in parameters.items() if ".lora_A." in name or ".lora_B." in name]
    score = [param for name, param in parameters.items() if ".score.modules_to_save." in name]
    if (
        len(lora) != 2 * target_count
        or len(score) != 1
        or len(parameters) != len(lora) + len(score)
    ):
        raise ValueError(f"Unexpected trainable Qwen parameters: {list(parameters)}")
