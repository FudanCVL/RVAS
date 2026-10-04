from typing import Literal
from collections import OrderedDict
from pycocotools import mask as _mask
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from mmengine.model import BaseModel
from xtuner.registry import BUILDER
from xtuner.model.utils import guess_load_checkpoint
from lesa.training.losses.point_sample import point_sample
from lesa.training.losses.point_sample import get_uncertain_point_coords_with_randomness
from peft import PeftModelForCausalLM
from transformers import AutoImageProcessor, AutoProcessor


class LESATrainModel(BaseModel):
    def __init__(
        self,
        mllm,
        tokenizer,
        grounding_encoder,
        video_manager,
        loss_mask=None,
        loss_dice=None,
        torch_dtype=torch.bfloat16,
        pretrained_pth=None,
        frozen_sam2_decoder=True,
        special_tokens=None,
        loss_sample_points=False,
        num_points=12544,
        template=None,
        arch_type: Literal["intern_vl", "qwen", "llava"] = "intern_vl",
        training_bs: int = 0,
        mask_loss_last_frame_only: bool = False,
        empty_gt_loss_weight: float = 0.3,
        empty_rollout_loss_weight: float = 0.15,
        temporal_sam2_rollout: bool = True,
        trigger_primary_loss_weight: float = 0.0,
        trigger_auxiliary_loss_weight: float = 0.4,
        controller_only_training: bool = False,
    ):
        super().__init__()
        if special_tokens is None:
            special_tokens = ["[SEG]"]
        as_special_tokens = ["[MEM]"]
        self.mllm = BUILDER.build(mllm)
        self.arch_type = arch_type
        tokenizer = BUILDER.build(tokenizer)
        self.tokenizer = tokenizer
        self._add_special_tokens(tokenizer, special_tokens)
        if arch_type == "qwen":
            processor = AutoProcessor.from_pretrained(
                mllm["model_path"], trust_remote_code=True
            )
            if hasattr(processor, "image_processor"):
                image_processor = processor.image_processor
            else:
                image_processor = AutoImageProcessor.from_pretrained(
                    mllm["model_path"], trust_remote_code=True
                )
            if (
                hasattr(processor, "video_processor")
                and processor.video_processor is not None
            ):
                video_processor = processor.video_processor
            else:
                video_processor = image_processor
            self.mllm._init_processor(image_processor, video_processor)
        self.grounding_encoder = BUILDER.build(grounding_encoder)
        self.grounding_encoder.requires_grad_(False)
        self.video_manager = BUILDER.build(video_manager)
        self.video_manager.requires_grad_(True)
        self.trigger_primary_loss_weight = float(trigger_primary_loss_weight)
        self.trigger_auxiliary_loss_weight = float(trigger_auxiliary_loss_weight)
        self.controller_only_training = bool(controller_only_training)
        self.mllm.model.config.memory_limits = list(self.video_manager.memory_limits)
        self.mllm.model.config.memory_tokens_per_slot = (
            self.video_manager.memory_tokens_per_slot
        )
        self.mllm.model.config.trigger_threshold = 0.4
        self.mllm.model.config.presence_on_threshold = 0.5
        self.mllm.model.config.presence_off_threshold = 0.4
        self.mllm.model.config.min_trigger_interval = 3
        self.mllm.model.config.controller_reset_mode = "soft"
        self.mllm.model.config.controller_supervision = "pending_response"
        if not frozen_sam2_decoder:
            self.grounding_encoder.sam2_model.sam_mask_decoder.requires_grad_(True)
        if self.arch_type == "qwen" and self.mllm.model.config.tie_word_embeddings:
            print("Untying embed_tokens and lm_head weights for Qwen model.")
            self.mllm.model.config.tie_word_embeddings = False
            lm_head = self.mllm.model.get_output_embeddings()
            if lm_head is not None:
                input_embeddings = self.mllm.model.get_input_embeddings()
                lm_head.weight = nn.Parameter(input_embeddings.weight.clone())
        in_dim = self.mllm.get_embedding_size()
        out_dim = self.grounding_encoder.hidden_dim
        video_dim = self.video_manager.hidden_dim
        self.text_hidden_fcs = nn.Sequential(
            nn.Linear(in_dim, in_dim),
            nn.ReLU(inplace=True),
            nn.Linear(in_dim, out_dim),
            nn.Dropout(0.0),
        )
        self.action_fc = nn.Sequential(
            nn.Linear(in_dim, video_dim),
            nn.ReLU(inplace=True),
            nn.Linear(video_dim, video_dim),
            nn.Dropout(0.0),
        )
        self.expression_fc = nn.Sequential(
            nn.Linear(in_dim, video_dim),
            nn.ReLU(inplace=True),
            nn.Linear(video_dim, video_dim),
            nn.Dropout(0.0),
        )
        self.img_fc = nn.Sequential(
            nn.Linear(in_dim, video_dim),
            nn.ReLU(inplace=True),
            nn.Linear(video_dim, video_dim),
            nn.Dropout(0.0),
        )
        self.mem_output_fc = nn.Sequential(
            nn.Linear(video_dim, video_dim),
            nn.ReLU(inplace=True),
            nn.Linear(video_dim, in_dim),
            nn.Dropout(0.0),
        )
        self.loss_mask = BUILDER.build(loss_mask)
        self.loss_dice = BUILDER.build(loss_dice)
        self.torch_dtype = torch_dtype
        loaded_compact_special_rows = False
        lora_prepared_before_load = False
        is_trainable_checkpoint = False
        if pretrained_pth is not None:
            pretrained_state_dict = guess_load_checkpoint(pretrained_pth)
            incompatible_shape_keys = []
            is_trainable_checkpoint = any(
                (
                    ".lora_A." in key or ".lora_B." in key
                    for key in pretrained_state_dict
                )
            )
            if is_trainable_checkpoint and self.mllm.use_llm_lora:
                self.mllm.manual_prepare_llm_for_lora()
                lora_prepared_before_load = True
            compact_input_key = "mllm.special_input_rows"
            compact_output_key = "mllm.special_output_rows"
            if (
                hasattr(self.mllm, "configure_special_token_rows")
                and compact_input_key in pretrained_state_dict
                and (compact_output_key in pretrained_state_dict)
            ):
                special_token_ids = tokenizer.convert_tokens_to_ids(special_tokens)
                self.mllm.configure_special_token_rows(special_token_ids)
                pretrained_state_dict["mllm.special_token_ids"] = torch.tensor(
                    special_token_ids, dtype=torch.long
                )
                loaded_compact_special_rows = True
            _own = dict(self.named_parameters())
            for k in list(pretrained_state_dict.keys()):
                if k not in _own:
                    continue
                old_w = pretrained_state_dict[k]
                new_w = _own[k].data
                if old_w.shape == new_w.shape:
                    continue
                if (
                    old_w.ndim == new_w.ndim
                    and old_w.ndim >= 1
                    and (old_w.shape[0] < new_w.shape[0])
                    and (old_w.shape[1:] == new_w.shape[1:])
                ):
                    expanded = new_w.clone()
                    expanded[: old_w.shape[0]] = old_w.to(expanded.dtype).to(
                        expanded.device
                    )
                    pretrained_state_dict[k] = expanded
                    print(
                        f"[vocab-expand] {k}: ckpt {tuple(old_w.shape)} -> model {tuple(new_w.shape)} (copy old rows, init new)"
                    )
                else:
                    incompatible_shape_keys.append(
                        f"{k}: ckpt {tuple(old_w.shape)} vs model {tuple(new_w.shape)}"
                    )
            if incompatible_shape_keys:
                raise RuntimeError(
                    "Incompatible non-vocabulary tensors in Sa2VA initializer:\n  "
                    + "\n  ".join(incompatible_shape_keys[:20])
                    + ("\n  ..." if len(incompatible_shape_keys) > 20 else "")
                )
            result = self.load_state_dict(pretrained_state_dict, strict=False)
            print(f"Load pretrained weight from {pretrained_pth}")
            if result.missing_keys:
                if is_trainable_checkpoint:
                    print(
                        f"Missing frozen-base keys (expected for compact trainable checkpoint): {len(result.missing_keys)}"
                    )
                else:
                    print(
                        f"Missing keys ({len(result.missing_keys)}): {result.missing_keys[:20]}{('...' if len(result.missing_keys) > 20 else '')}"
                    )
            if result.unexpected_keys:
                print(
                    f"Unexpected keys ({len(result.unexpected_keys)}): {result.unexpected_keys[:20]}{('...' if len(result.unexpected_keys) > 20 else '')}"
                )
            allowed_missing_prefixes = (
                "mllm.special_input_rows",
                "mllm.special_output_rows",
                "mllm.special_token_ids",
                "video_manager.",
                "action_fc.",
                "expression_fc.",
                "img_fc.",
                "mem_output_fc.",
            )
            if is_trainable_checkpoint:
                required_prefixes = (
                    "video_manager.",
                    "action_fc.",
                    "expression_fc.",
                    "img_fc.",
                    "mem_output_fc.",
                    "text_hidden_fcs.",
                    "mllm.special_input_rows",
                    "mllm.special_output_rows",
                )
                absent_prefixes = [
                    prefix
                    for prefix in required_prefixes
                    if not any(
                        (key.startswith(prefix) for key in pretrained_state_dict)
                    )
                ]
                if absent_prefixes or result.unexpected_keys:
                    raise RuntimeError(
                        f"Trainable LESA checkpoint is incompatible with this model. Absent required prefixes: {absent_prefixes}; unexpected keys ({len(result.unexpected_keys)}): {result.unexpected_keys[:20]}"
                    )
            else:
                disallowed_missing = [
                    key
                    for key in result.missing_keys
                    if not key.startswith(allowed_missing_prefixes)
                ]
                if disallowed_missing or result.unexpected_keys:
                    raise RuntimeError(
                        f"Sa2VA initializer is incompatible with LESA. Disallowed missing keys ({len(disallowed_missing)}): {disallowed_missing[:20]}; unexpected keys ({len(result.unexpected_keys)}): {result.unexpected_keys[:20]}"
                    )
            if self.arch_type == "qwen":
                print("Force updating lm_head weight from pretrained state_dict.")
                lm_head_key = "mllm.model.lm_head.weight"
                if lm_head_key in pretrained_state_dict:
                    lm_head_weight = pretrained_state_dict[lm_head_key]
                    self.mllm.model.get_output_embeddings().weight.data.copy_(
                        lm_head_weight
                    )
                    print(
                        f"Successfully updated lm_head weight from key: {lm_head_key}"
                    )
                else:
                    print(
                        f"Warning: lm_head weight key '{lm_head_key}' not found in pretrained_state_dict."
                    )
        num_added = self._add_special_tokens(tokenizer, as_special_tokens)
        if hasattr(self.mllm, "configure_special_token_rows") and (
            not loaded_compact_special_rows
        ):
            special_token_ids = tokenizer.convert_tokens_to_ids(special_tokens)
            self.mllm.configure_special_token_rows(special_token_ids)
        self.loss_sample_points = loss_sample_points
        self.num_points = num_points
        self.oversample_ratio = 3.0
        self.importance_sample_ratio = 0.75
        self.mask_loss_last_frame_only = mask_loss_last_frame_only
        self.empty_gt_loss_weight = float(empty_gt_loss_weight)
        self.empty_rollout_loss_weight = float(empty_rollout_loss_weight)
        self.temporal_sam2_rollout = bool(temporal_sam2_rollout)
        self.template = template
        self.bs = training_bs
        if self.mllm.use_llm_lora and (not lora_prepared_before_load):
            self.mllm.manual_prepare_llm_for_lora()
        if self.controller_only_training:
            self.mllm.requires_grad_(False)
            self.grounding_encoder.requires_grad_(False)
            self.text_hidden_fcs.requires_grad_(False)
            self.mem_output_fc.requires_grad_(False)
            self.video_manager.requires_grad_(True)
            self.action_fc.requires_grad_(True)
            self.expression_fc.requires_grad_(True)
            self.img_fc.requires_grad_(True)

    def _add_special_tokens(self, tokenizer, special_tokens):
        num_added = self.mllm.add_special_tokens(tokenizer, special_tokens)
        self.seg_token_idx = tokenizer("[SEG]", add_special_tokens=False).input_ids[0]
        self.mem_token_idx = tokenizer("[MEM]", add_special_tokens=False).input_ids[0]
        self.task_plan_token_idx = tokenizer(
            "<TASK_PLAN>", add_special_tokens=False
        ).input_ids[0]
        self.task_seg_token_idx = tokenizer(
            "<TASK_SEG>", add_special_tokens=False
        ).input_ids[0]
        self.img_token_idx = tokenizer.convert_tokens_to_ids("<img>")
        self.mllm.mem_token_id = self.mem_token_idx
        return num_added

    def load_state_dict(self, state_dict, strict: bool = True, assign: bool = False):
        state_dict = {
            key.replace(".gamma", ".g_weight")
            if key.startswith("grounding_encoder.")
            else key: value
            for key, value in state_dict.items()
        }
        return super().load_state_dict(state_dict, strict, assign)

    def _merge_lora(self):
        if isinstance(self.mllm.model, PeftModelForCausalLM):
            self.mllm.model = self.mllm.model.merge_and_unload()
            return
        try:
            self.mllm.model.language_model = (
                self.mllm.model.language_model.merge_and_unload()
            )
        except:
            print("Skip language model, no LoRA in it !!!")
        try:
            self.mllm.model.vision_model = (
                self.mllm.model.vision_model.merge_and_unload()
            )
        except:
            print("Skip vision encoder, no LoRA in it !!!")
        return

    def all_state_dict(self, *args, **kwargs):
        state_dict = super().state_dict(*args, **kwargs)
        return state_dict

    def state_dict(self, *args, **kwargs):
        prefix = kwargs.pop("prefix", "")
        state_dict_mllm = self.mllm.state_dict(*args, prefix=prefix + "mllm.", **kwargs)
        state_dict_sam2 = self.grounding_encoder.state_dict(
            *args, prefix=prefix + "grounding_encoder.", **kwargs
        )
        state_dict_text = self.text_hidden_fcs.state_dict(
            *args, prefix=prefix + "text_hidden_fcs.", **kwargs
        )
        state_dict_video = self.video_manager.state_dict(
            *args, prefix=prefix + "video_manager.", **kwargs
        )
        state_dict_action = self.action_fc.state_dict(
            *args, prefix=prefix + "action_fc.", **kwargs
        )
        state_dict_exp = self.expression_fc.state_dict(
            *args, prefix=prefix + "expression_fc.", **kwargs
        )
        state_dict_img = self.img_fc.state_dict(
            *args, prefix=prefix + "img_fc.", **kwargs
        )
        state_dict_mem = self.mem_output_fc.state_dict(
            *args, prefix=prefix + "mem_output_fc.", **kwargs
        )
        to_return = OrderedDict()
        to_return.update(state_dict_mllm)
        to_return.update(
            {
                k: v
                for (k, v) in state_dict_sam2.items()
                if k.startswith("grounding_encoder.sam2_model.sam_mask_decoder")
            }
        )
        to_return.update(state_dict_text)
        to_return.update(state_dict_video)
        to_return.update(state_dict_action)
        to_return.update(state_dict_exp)
        to_return.update(state_dict_img)
        to_return.update(state_dict_mem)
        return to_return

    def check_obj_number(
        self, pred_embeddings_list_video, gt_masks_video, fix_number=5
    ):
        assert len(pred_embeddings_list_video) == len(gt_masks_video)
        ret_pred_embeddings_list_video = []
        ret_gt_masks_video = []
        for pred_mebeds, gt_masks in zip(pred_embeddings_list_video, gt_masks_video):
            if len(pred_mebeds) != len(gt_masks):
                min_num = min(len(pred_mebeds), len(gt_masks))
                pred_mebeds = pred_mebeds[:min_num]
                gt_masks = gt_masks[:min_num]
            if len(pred_mebeds) != fix_number:
                if len(pred_mebeds) > fix_number:
                    _idxs = torch.randperm(pred_mebeds.shape[0])
                    _idxs = _idxs[:fix_number]
                    pred_mebeds = pred_mebeds[_idxs]
                    gt_masks = gt_masks[_idxs]
                else:
                    n_repeat = fix_number // len(pred_mebeds) + 1
                    pred_mebeds = torch.cat([pred_mebeds] * n_repeat, dim=0)[
                        :fix_number
                    ]
                    gt_masks = torch.cat([gt_masks] * n_repeat, dim=0)[:fix_number]
            ret_pred_embeddings_list_video.append(pred_mebeds)
            ret_gt_masks_video.append(gt_masks)
        return (ret_pred_embeddings_list_video, ret_gt_masks_video)

    def _get_pesudo_data(self, dtype, device):
        g_pixel_values = torch.zeros((3, 1024, 1024), dtype=dtype, device=device)
        g_pixel_values = [g_pixel_values] * self.bs
        frames_per_batch = [1] * self.bs
        gt_masks = torch.zeros((5, 256, 256), dtype=torch.uint8, device=device)
        gt_masks = [gt_masks] * self.bs
        return (g_pixel_values, frames_per_batch, gt_masks)

    def forward(self, data, data_samples=None, mode="loss"):
        g_pixel_values = data.pop("g_pixel_values", None)
        gt_masks = data.pop("masks", None)
        frames_per_batch = data.pop("frames_per_batch", None)
        input_ids = data["input_ids"]
        memory_pixel_values = data.pop("memory_pixel_values", None)
        done_labels = data.pop("done_labels", None)
        presence_label = data.pop("presence_label", None)
        action_text = data.pop("action_text", None)
        current_action_text = data.pop("current_action_text", None)
        memory_calibrate_at = data.pop("memory_calibrate_at", None)
        controller_event_positions = data.pop("controller_event_positions", None)
        controller_event_actions = data.pop("controller_event_actions", None)
        dynamic_calibration = data.pop("dynamic_calibration", None)
        expression = data.pop("expression", None)
        if memory_calibrate_at is not None:
            memory_calibrate_at = memory_calibrate_at[0]
            if torch.is_tensor(memory_calibrate_at):
                memory_calibrate_at = memory_calibrate_at.tolist()
        if controller_event_positions is not None:
            if len(controller_event_positions) != 1:
                raise ValueError("Controller events currently require batch_size=1")
            controller_event_positions = controller_event_positions[0]
            controller_event_actions = controller_event_actions[0]
            dynamic_calibration = bool(dynamic_calibration[0])

        def _embed_text(text_list):
            inputs = self.tokenizer(text_list, return_tensors="pt", padding=True).to(
                input_ids.device
            )
            if self.arch_type == "intern_vl":
                embeds = self.mllm.model.language_model.get_input_embeddings()(
                    inputs.input_ids
                )
            else:
                embeds = self.mllm.model.get_input_embeddings()(inputs.input_ids)
            return (embeds, inputs.attention_mask)

        if memory_pixel_values is not None:
            assert action_text is not None and expression is not None
            (action_embeds, action_mask) = _embed_text(action_text)
            action_embeds = self.action_fc(action_embeds)
            if current_action_text is not None:
                (current_action_embeds, current_action_mask) = _embed_text(
                    current_action_text
                )
                current_action_embeds = self.action_fc(current_action_embeds)
            else:
                (current_action_embeds, current_action_mask) = (
                    action_embeds,
                    action_mask,
                )
            controller_event_action_embeds = None
            controller_event_action_mask = None
            if controller_event_positions is not None and controller_event_actions:
                (controller_event_action_embeds, controller_event_action_mask) = (
                    _embed_text(controller_event_actions)
                )
                controller_event_action_embeds = self.action_fc(
                    controller_event_action_embeds
                )
            (expression_embeds, expression_mask) = _embed_text(expression)
            expression_embeds = self.expression_fc(expression_embeds)
            if self.arch_type == "intern_vl":
                (B, N, C, H, W) = memory_pixel_values.shape
                memory_pixel_values = memory_pixel_values.view(B * N, C, H, W)
                memory_img_embeds = self.mllm.model.extract_feature(
                    memory_pixel_values.to(self.mllm.model.vision_model.dtype)
                )
                memory_img_embeds = memory_img_embeds.view(
                    B, N, -1, memory_img_embeds.shape[-1]
                )
            elif self.arch_type == "qwen":
                (B, N) = memory_pixel_values.shape[:2]
                memory_image_grid_thw = data.pop("memory_image_grid_thw", None)
                memory_pixel_values = memory_pixel_values.flatten(0, 1)
                if memory_image_grid_thw is not None:
                    memory_image_grid_thw = memory_image_grid_thw.flatten(0, 1)
                    memory_img_embeds = self.mllm.model.visual(
                        memory_pixel_values, grid_thw=memory_image_grid_thw
                    )
                else:
                    memory_img_embeds = self.mllm.model.visual(memory_pixel_values)
                memory_img_embeds = memory_img_embeds.view(
                    B, N, -1, memory_img_embeds.shape[-1]
                )
            memory_img_embeds = self.img_fc(memory_img_embeds)
            controller_kwargs = {}
            if controller_event_positions is not None:
                controller_kwargs = dict(
                    controller_event_positions=controller_event_positions,
                    controller_event_action_embeds=controller_event_action_embeds,
                    controller_event_action_mask=controller_event_action_mask,
                    dynamic_calibration=dynamic_calibration,
                )
            video_outputs = self.video_manager(
                memory_img_embeds,
                action_embeds,
                expression_embeds,
                action_mask=action_mask,
                expression_mask=expression_mask,
                current_action_embeds=current_action_embeds,
                current_action_mask=current_action_mask,
                calibrate_at=memory_calibrate_at,
                **controller_kwargs,
            )
            if not self.controller_only_training:
                data["mem_embds"] = self.mem_output_fc(video_outputs["memory_tokens"])
        elif (input_ids == self.mem_token_idx).any():
            B = input_ids.shape[0]
            init_mem_tokens = self.video_manager.init_memory_tokens(
                B, input_ids.device, self.torch_dtype
            )
            data["mem_embds"] = self.mem_output_fc(init_mem_tokens)
        if self.controller_only_training:
            if memory_pixel_values is None:
                raise RuntimeError("Controller-only training requires memory sequences")
            if done_labels is None or presence_label is None:
                raise RuntimeError(
                    "Controller-only training requires P_t and V_t labels"
                )
            indices = video_outputs["selected_indices"]
            target_p = video_outputs.get(
                "done_targets", done_labels[:, indices]
            ).float()
            target_v = presence_label[:, indices].float()
            target_y = torch.maximum(target_p, target_v)
            loss_trigger = (
                F.binary_cross_entropy_with_logits(
                    video_outputs["trigger_logits"].float(), target_y, reduction="mean"
                )
                * self.trigger_primary_loss_weight
            )
            loss_done = (
                F.binary_cross_entropy_with_logits(
                    video_outputs["done_logits"].float(), target_p, reduction="mean"
                )
                * self.trigger_auxiliary_loss_weight
            )
            loss_presence = (
                F.binary_cross_entropy_with_logits(
                    video_outputs["presence_logits"].float(), target_v, reduction="mean"
                )
                * self.trigger_auxiliary_loss_weight
            )
            zero = loss_trigger * 0.0
            for module in (
                self.video_manager,
                self.action_fc,
                self.expression_fc,
                self.img_fc,
            ):
                for parameter in module.parameters():
                    if parameter.requires_grad:
                        zero = zero + parameter.reshape(-1)[0] * 0.0
            return {
                "loss_mask": zero.clone(),
                "loss_dice": zero.clone(),
                "llm_loss": zero.clone(),
                "loss_done": loss_done,
                "loss_presence": loss_presence,
                "loss_trigger": loss_trigger,
            }
        output = self.mllm(data, data_samples, mode)
        _zero = output.loss * 0.0
        for module in (
            self.video_manager,
            self.action_fc,
            self.expression_fc,
            self.img_fc,
            self.text_hidden_fcs,
            self.grounding_encoder,
        ):
            for parameter in module.parameters():
                if parameter.requires_grad:
                    _zero = _zero + parameter.reshape(-1)[0] * 0.0
        loss_dict = {
            "loss_mask": _zero.clone(),
            "loss_dice": _zero.clone(),
            "llm_loss": output.loss,
            "loss_done": _zero.clone(),
            "loss_presence": _zero.clone(),
            "loss_trigger": _zero.clone(),
        }
        if memory_pixel_values is not None:
            indices = video_outputs["selected_indices"]
            if done_labels is not None and presence_label is not None:
                sampled_gt_done = video_outputs.get(
                    "done_targets", done_labels[:, indices]
                ).float()
                sampled_gt_presence = presence_label[:, indices].float()
                sampled_gt_trigger = torch.maximum(sampled_gt_done, sampled_gt_presence)
                loss_dict["loss_trigger"] = (
                    F.binary_cross_entropy_with_logits(
                        video_outputs["trigger_logits"].float(),
                        sampled_gt_trigger,
                        reduction="mean",
                    )
                    * self.trigger_primary_loss_weight
                )
                loss_dict["loss_done"] = (
                    F.binary_cross_entropy_with_logits(
                        video_outputs["done_logits"].float(),
                        sampled_gt_done,
                        reduction="mean",
                    )
                    * self.trigger_auxiliary_loss_weight
                )
                loss_dict["loss_presence"] = (
                    F.binary_cross_entropy_with_logits(
                        video_outputs["presence_logits"].float(),
                        sampled_gt_presence,
                        reduction="mean",
                    )
                    * self.trigger_auxiliary_loss_weight
                )
        if gt_masks is None:
            seg_zero = _zero
            loss_dict["loss_mask"] = seg_zero.clone()
            loss_dict["loss_dice"] = seg_zero.clone()
            return loss_dict
        if g_pixel_values is None or frames_per_batch is None:
            raise RuntimeError(
                "Segmentation targets require g_pixel_values and frames_per_batch"
            )
        seg_valid = True
        seg_token_mask = input_ids == self.seg_token_idx
        hidden_states = self.text_hidden_fcs(output.hidden_states[-1])
        pred_embeddings = hidden_states[seg_token_mask] + _zero
        seg_token_counts = seg_token_mask.int().sum(-1)
        pred_embeddings_list_ = torch.split(
            pred_embeddings, seg_token_counts.tolist(), dim=0
        )
        pred_embeddings_list = []
        for item in pred_embeddings_list_:
            if len(item) != 0:
                pred_embeddings_list.append(item)
        gt_masks_video = self.process_video_gt_masks(gt_masks, frames_per_batch)
        g_pixel_values = torch.stack(
            [self.grounding_encoder.preprocess_image(pixel) for pixel in g_pixel_values]
        )
        sam2_dtype = next(self.grounding_encoder.sam2_model.parameters()).dtype
        g_pixel_values = g_pixel_values.to(dtype=sam2_dtype)
        num_objs = 1
        sam_states = self.grounding_encoder.get_sam2_embeddings(
            g_pixel_values, expand_size=num_objs
        )
        if self.temporal_sam2_rollout and seg_valid:
            if len(pred_embeddings_list_) != len(frames_per_batch):
                raise RuntimeError(
                    f"[SEG] token/sample mismatch: {len(pred_embeddings_list_)} token groups for {len(frames_per_batch)} samples"
                )
            seed_embeddings = []
            for sample_embeddings in pred_embeddings_list_:
                if len(sample_embeddings) == 0:
                    raise RuntimeError(
                        "Segmentation training sample has no [SEG] token"
                    )
                seed_embeddings.append(sample_embeddings[-1:])
            num_frames = sum(frames_per_batch)
            language_embeddings = torch.cat(seed_embeddings, dim=0)[:, None]
            pred_masks = self.grounding_encoder.temporal_language_embd(
                sam_states, seed_embeddings, frames_per_batch
            )
        else:
            pred_embeddings_list_video = self.generate_video_pred_embeddings(
                pred_embeddings_list, frames_per_batch
            )
            (pred_embeddings_list_video, gt_masks_video) = self.check_obj_number(
                pred_embeddings_list_video, gt_masks_video, fix_number=1
            )
            num_objs = pred_embeddings_list_video[0].shape[0]
            num_frames = len(pred_embeddings_list_video)
            language_embeddings = torch.cat(pred_embeddings_list_video, dim=0)[:, None]
            pred_masks = self.grounding_encoder.inject_language_embd(
                sam_states, language_embeddings, nf_nobj=(num_frames, num_objs)
            )
        gt_masks = []
        for mask in gt_masks_video:
            masks = F.interpolate(
                mask.unsqueeze(0), size=pred_masks.shape[-2:], mode="nearest"
            ).squeeze(0)
            gt_masks.append(masks)
        gt_masks = torch.stack(gt_masks, dim=0)
        gt_masks = gt_masks.flatten(0, 1)
        pred_masks = pred_masks.flatten(0, 1)
        last_frame_indices = []
        curr_mask_idx = 0
        for frames_num in frames_per_batch:
            start = curr_mask_idx + (frames_num - 1) * num_objs
            end = curr_mask_idx + frames_num * num_objs
            last_frame_indices.extend(range(start, end))
            curr_mask_idx += frames_num * num_objs
        if self.mask_loss_last_frame_only:
            last_frame_indices_t = torch.tensor(
                last_frame_indices, device=pred_masks.device
            )
            gt_masks = gt_masks[last_frame_indices_t]
            pred_masks = pred_masks[last_frame_indices_t]
        with torch.no_grad():
            is_empty = gt_masks.flatten(1).sum(dim=1) == 0
        loss_weight = torch.where(
            is_empty,
            torch.full_like(
                is_empty, self.empty_gt_loss_weight, dtype=pred_masks.dtype
            ),
            torch.ones_like(is_empty, dtype=pred_masks.dtype),
        )
        if not self.mask_loss_last_frame_only:
            offset = 0
            for frames_num in frames_per_batch:
                span = frames_num * num_objs
                sample_slice = slice(offset, offset + span)
                if bool(is_empty[sample_slice].all()):
                    loss_weight[sample_slice] = self.empty_rollout_loss_weight
                offset += span
        bs = len(pred_masks)
        (loss_mask, loss_dice) = (0, 0)
        if len(pred_masks) != len(gt_masks):
            print(
                f"Pred mask shape {pred_masks.shape} is not equal to gt_mask shape {gt_masks.shape} !!!"
            )
            min_num = min(len(pred_masks), len(gt_masks))
            pred_masks = pred_masks[:min_num]
            gt_masks = gt_masks[:min_num]
            loss_weight = loss_weight[:min_num]
            seg_valid = False
        if self.loss_sample_points:
            (sampled_pred_mask, sampled_gt_mask) = self.sample_points(
                pred_masks, gt_masks
            )
            sam_loss_dice = self.loss_dice(
                sampled_pred_mask,
                sampled_gt_mask,
                weight=loss_weight,
                avg_factor=len(gt_masks) + 0.0001,
            )
            point_weight = (
                loss_weight[:, None].expand(-1, sampled_pred_mask.shape[1]).reshape(-1)
            )
            sam_loss_mask = self.loss_mask(
                sampled_pred_mask.reshape(-1),
                sampled_gt_mask.reshape(-1),
                weight=point_weight,
                avg_factor=pred_masks.shape[0] * sampled_pred_mask.shape[1] + 0.0001,
            )
        else:
            sam_loss_mask = self.loss_mask(
                pred_masks, gt_masks, weight=loss_weight[:, None, None]
            )
            sam_loss_dice = self.loss_dice(pred_masks, gt_masks, weight=loss_weight)
        loss_mask += sam_loss_mask
        loss_dice += sam_loss_dice
        if not seg_valid:
            _scale = 0.0
        else:
            _scale = 1.0
        loss_mask = loss_mask * _scale
        loss_dice = loss_dice * _scale
        loss_dict["loss_mask"] = loss_mask
        loss_dict["loss_dice"] = loss_dice
        return loss_dict

    def predict_forward(self, data):
        pass

    def sample_points(self, mask_pred, gt_masks):
        gt_masks = gt_masks.unsqueeze(1)
        gt_masks = gt_masks.to(mask_pred)
        mask_pred = mask_pred.unsqueeze(1)
        with torch.no_grad():
            points_coords = get_uncertain_point_coords_with_randomness(
                mask_pred.to(torch.float32),
                None,
                self.num_points,
                self.oversample_ratio,
                self.importance_sample_ratio,
            )
            mask_point_targets = point_sample(gt_masks.float(), points_coords).squeeze(
                1
            )
        mask_point_preds = point_sample(
            mask_pred.to(torch.float32), points_coords.to(torch.float32)
        ).squeeze(1)
        return (
            mask_point_preds.to(mask_pred.dtype),
            mask_point_targets.to(mask_pred.dtype),
        )

    def generate_video_pred_embeddings(self, pred_embeddings_list, frames_per_batch):
        assert len(pred_embeddings_list) == len(frames_per_batch), (
            len(pred_embeddings_list),
            len(frames_per_batch),
        )
        pred_embeddings_list_video = []
        for pred_embedding_batch, frame_nums in zip(
            pred_embeddings_list, frames_per_batch
        ):
            pred_embeddings_list_video += [pred_embedding_batch] * frame_nums
        return pred_embeddings_list_video

    def process_video_gt_masks(self, gt_masks, frames_per_batch):
        gt_masks_video = []
        assert len(gt_masks) == len(frames_per_batch)
        for gt_masks_batch, frames_num in zip(gt_masks, frames_per_batch):
            (N, H, W) = gt_masks_batch.shape
            assert N % frames_num == 0
            gt_masks_batch = gt_masks_batch.reshape(N // frames_num, frames_num, H, W)
            for i in range(frames_num):
                gt_masks_video.append(gt_masks_batch[:, i])
        return gt_masks_video

    def preparing_for_generation(self, metainfo, **kwargs):
        raise NotImplementedError(
            "Use LESAChatModel.predict_forward_rvas for inference."
        )


def get_seg_hidden_states(hidden_states, output_ids, seg_id):
    seg_mask = output_ids == seg_id
    n_out = len(seg_mask)
    return hidden_states[-n_out:][seg_mask]


def mask_to_rle(mask):
    rle = []
    for m in mask:
        rle.append(_mask.encode(np.asfortranarray(m.astype(np.uint8))))
        rle[-1]["counts"] = rle[-1]["counts"].decode()
    return rle
