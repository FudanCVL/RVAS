import argparse

import torch
from mmengine.config import Config
from xtuner.model.utils import guess_load_checkpoint
from xtuner.registry import BUILDER

from lesa.runtime.configuration_sa2va_chat import Sa2VAChatConfig
from lesa.runtime.modeling_lesa_chat import LESAChatModel


def main():
    parser = argparse.ArgumentParser(
        description="Export a LESA training checkpoint to safetensors."
    )
    parser.add_argument("config")
    parser.add_argument("checkpoint")
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    cfg = Config.fromfile(args.config)
    model = BUILDER.build(cfg.model)
    state = guess_load_checkpoint(args.checkpoint)
    state["mllm.special_token_ids"] = torch.tensor(
        model.tokenizer.convert_tokens_to_ids(cfg.special_tokens), dtype=torch.long
    )
    model.load_state_dict(state, strict=False)
    del state
    model = model.to(device=args.device, dtype=torch.bfloat16)
    model._merge_lora()
    model.mllm.merge_special_token_rows()
    model.mllm.model.transfer_to_hf = True
    model.mllm.model.modules_to_save = None
    model.mllm.model.language_model.modules_to_save = None

    fields = model.mllm.model.config.to_dict()
    for section in (fields, fields["llm_config"], fields["vision_config"]):
        section.pop("auto_map", None)
        section.pop("_name_or_path", None)
    fields.pop("controller_supervision", None)
    fields.pop("controller_reset_mode", None)
    fields.update(
        architectures=["LESAChatModel"],
        template=cfg.template,
        use_llm_lora=0,
        use_backbone_lora=0,
        video_memory_hidden_dim=model.video_manager.hidden_dim,
        memory_limits=list(model.video_manager.memory_limits),
        memory_tokens_per_slot=model.video_manager.memory_tokens_per_slot,
        trigger_threshold=0.4,
        lookback_frames=8,
    )
    fields["llm_config"]["vocab_size"] = len(model.tokenizer)
    config = Sa2VAChatConfig(**fields)
    state = {}
    for key, tensor in model.all_state_dict().items():
        if key in {
            "mllm.special_token_ids",
            "mllm.special_input_rows",
            "mllm.special_output_rows",
        }:
            continue
        key = key.removeprefix("mllm.model.").replace(".gamma", ".g_weight")
        state[key] = tensor
    exported = LESAChatModel(
        config,
        vision_model=model.mllm.model.vision_model,
        language_model=model.mllm.model.language_model,
    ).to(device=args.device, dtype=torch.bfloat16)
    exported.load_state_dict(state)
    exported.save_pretrained(args.output, safe_serialization=True, max_shard_size="5GB")
    model.tokenizer._auto_class = None
    model.tokenizer.init_kwargs.pop("auto_map", None)
    model.tokenizer.save_pretrained(args.output)
    print(f"Saved inference weights to {args.output}")


if __name__ == "__main__":
    main()
