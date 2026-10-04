import torch
import torch.distributed
import torch.nn as nn
import torch.nn.functional as F
from peft import get_peft_model
from xtuner.model import InternVL_V1_5
from xtuner.model.utils import find_all_linear_names
from typing import List, Optional, Tuple, Union
from transformers.modeling_outputs import CausalLMOutputWithPast
from torch.nn import CrossEntropyLoss
from mmengine import print_log
from mmengine.model import BaseModel
from lesa.runtime.configuration_sa2va_chat import Sa2VAChatConfig
from lesa.runtime.modeling_intern_vit import InternVisionModel
from lesa.runtime.modeling_internlm2 import InternLM2ForCausalLM
from lesa.runtime.modeling_lesa_chat import LESAChatModel
from lesa.runtime.tokenization_internlm2 import InternLM2Tokenizer
from .utils import decode_tokens_with_counts


class InternVLBackbone(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.select_layer = config.select_layer
        self.downsample_ratio = config.downsample_ratio
        self.ps_version = config.ps_version
        self.vision_model = InternVisionModel._from_config(
            config.vision_config, torch_dtype=torch.bfloat16
        )
        self.language_model = InternLM2ForCausalLM._from_config(
            config.llm_config, torch_dtype=torch.bfloat16
        )
        vision_dim = config.vision_config.hidden_size * int(1 / self.downsample_ratio) ** 2
        language_dim = config.llm_config.hidden_size
        self.mlp1 = nn.Sequential(
            nn.LayerNorm(vision_dim),
            nn.Linear(vision_dim, language_dim),
            nn.GELU(),
            nn.Linear(language_dim, language_dim),
        ).to(torch.bfloat16)

    pixel_shuffle = LESAChatModel.pixel_shuffle
    extract_feature = LESAChatModel.extract_feature


class InternVLMLLM(InternVL_V1_5):
    def __init__(
        self,
        model_path: str,
        freeze_llm: bool = False,
        freeze_visual_encoder: bool = False,
        llm_lora: Optional[dict] = None,
        visual_encoder_lora: Optional[dict] = None,
    ):
        BaseModel.__init__(self)
        self.freeze_llm = freeze_llm
        self.freeze_visual_encoder = freeze_visual_encoder
        self.quantization_vit = False
        self.quantization_llm = False
        config = Sa2VAChatConfig.from_pretrained(model_path)
        config.vision_config.use_flash_attn = True
        config.llm_config.attn_implementation = "flash_attention_2"
        self.model = InternVLBackbone(config)
        tokenizer = InternLM2Tokenizer.from_pretrained(model_path)
        self.model.img_context_token_id = tokenizer.convert_tokens_to_ids("<IMG_CONTEXT>")
        self.model.language_model.requires_grad_(not freeze_llm)
        self.model.vision_model.requires_grad_(not freeze_visual_encoder)
        self.model.language_model.enable_input_require_grads()
        self.gradient_checkpointing_enable()
        self._count = 0
        self.llm_lora_config = llm_lora
        self.visual_encoder_lora_config = visual_encoder_lora
        self.use_llm_lora = llm_lora is not None
        self.use_visual_encoder_lora = visual_encoder_lora is not None
        self._last_final_hidden_state = None
        final_norm = self.model.language_model.model.norm
        self._final_hidden_hook = final_norm.register_forward_hook(
            self._capture_final_hidden_state
        )
        self.tokenizer = None
        self.special_input_rows = None
        self.special_output_rows = None
        self.register_buffer(
            "special_token_ids", torch.empty(0, dtype=torch.long), persistent=True
        )

    def add_special_tokens(self, tokenizer, special_tokens: List[str]) -> int:
        print_log(
            f"{self.__class__.__name__}:add_special_tokens [Before] The total number of tokens is now {len(tokenizer)}",
            logger="current",
        )
        num_new_tokens = tokenizer.add_tokens(special_tokens, special_tokens=True)
        if num_new_tokens > 0:
            self.model.language_model.resize_token_embeddings(
                len(tokenizer), mean_resizing=False
            )
            print_log(
                f"{self.__class__.__name__}:add_special_tokens Added {num_new_tokens} special tokens",
                logger="current",
            )
            print_log(
                f"{self.__class__.__name__}:add_special_tokens [After] The total number of tokens is now {len(tokenizer)}",
                logger="current",
            )
        self.tokenizer = tokenizer
        return num_new_tokens

    def manual_prepare_llm_for_lora(self):
        if self.llm_lora_config is None:
            raise RuntimeError("manual_prepare_llm_for_lora called without a config")
        if self.quantization_llm:
            self._prepare_llm_for_lora(self.llm_lora_config)
        else:
            lora_config = self._parse_lora_config(self.llm_lora_config)
            if lora_config.target_modules is None:
                lora_config.target_modules = find_all_linear_names(
                    self.model.language_model
                )
            self.model.language_model = get_peft_model(
                self.model.language_model, lora_config
            )
        lora_parameters = [
            (name, parameter)
            for (name, parameter) in self.model.language_model.named_parameters()
            if "lora_" in name and parameter.requires_grad
        ]
        if not lora_parameters:
            raise RuntimeError(
                "LLM LoRA was requested but no trainable lora_* parameters were inserted into the language model"
            )
        self.llm_lora_trainable_parameters = sum(
            (parameter.numel() for (_, parameter) in lora_parameters)
        )
        base_dtypes = {
            parameter.dtype
            for (name, parameter) in self.model.language_model.named_parameters()
            if "lora_" not in name and parameter.numel() > 0
        }
        if not self.quantization_llm and torch.float32 in base_dtypes:
            raise RuntimeError(
                "Non-quantized frozen LLM base was unexpectedly upcast to FP32 during LoRA preparation"
            )

    def _capture_final_hidden_state(self, module, inputs, output):
        self._last_final_hidden_state = output

    def _get_causal_lm_components(self):
        language_model = self.model.language_model
        causal_lm = (
            language_model.get_base_model()
            if hasattr(language_model, "get_base_model")
            else language_model
        )
        decoder = causal_lm.model
        output_embeddings = causal_lm.get_output_embeddings()
        if output_embeddings is None:
            raise RuntimeError("Language-model output embeddings are unavailable")
        return (decoder, output_embeddings)

    def configure_special_token_rows(self, token_ids: List[int]):
        token_ids = [int(token_id) for token_id in token_ids]
        if not token_ids or len(set(token_ids)) != len(token_ids):
            raise ValueError(f"Invalid special token ids: {token_ids}")
        ids = torch.tensor(token_ids, dtype=torch.long)
        input_embeddings = self.model.language_model.get_input_embeddings()
        output_embeddings = self.model.language_model.get_output_embeddings()
        if output_embeddings is None:
            raise RuntimeError("InternLM2 output embeddings are unavailable")
        with torch.no_grad():
            input_rows = input_embeddings.weight.detach().cpu()[ids].clone()
            output_rows = output_embeddings.weight.detach().cpu()[ids].clone()
        self.special_token_ids = ids
        self.special_input_rows = nn.Parameter(input_rows)
        self.special_output_rows = nn.Parameter(output_rows)

    def _replace_special_input_rows(self, input_ids, input_embeds):
        if self.special_token_ids.numel() == 0:
            return input_embeds
        ids = self.special_token_ids.to(input_ids.device)
        matches = input_ids.unsqueeze(-1).eq(ids)
        is_special = matches.any(dim=-1, keepdim=True)
        row_indices = matches.to(torch.int64).argmax(dim=-1)
        replacement = F.embedding(
            row_indices, self.special_input_rows.to(input_embeds.dtype)
        )
        return torch.where(is_special, replacement, input_embeds)

    def _replace_special_output_logits(self, hidden_states, logits):
        if self.special_token_ids.numel() == 0:
            return logits
        ids = self.special_token_ids.to(logits.device)
        special_logits = F.linear(
            hidden_states.to(self.special_output_rows.dtype), self.special_output_rows
        ).to(logits.dtype)
        return logits.index_copy_(dim=-1, index=ids, source=special_logits)

    def merge_special_token_rows(self):
        if self.special_token_ids.numel() == 0:
            return
        ids = self.special_token_ids.to(
            self.model.language_model.get_input_embeddings().weight.device
        )
        input_embeddings = self.model.language_model.get_input_embeddings()
        output_embeddings = self.model.language_model.get_output_embeddings()
        with torch.no_grad():
            input_embeddings.weight.index_copy_(
                0, ids, self.special_input_rows.to(input_embeddings.weight)
            )
            output_embeddings.weight.index_copy_(
                0,
                ids.to(output_embeddings.weight.device),
                self.special_output_rows.to(output_embeddings.weight),
            )

    def get_embedding_size(self):
        return self.model.config.llm_config.hidden_size

    def state_dict(self, *args, **kwargs):
        state_dict = super().state_dict(*args, **kwargs)
        prefix = kwargs.get("prefix", "")
        state_dict[prefix + "special_token_ids"] = self.special_token_ids.detach()
        if self.special_input_rows is not None:
            state_dict[prefix + "special_input_rows"] = self.special_input_rows.detach()
        if self.special_output_rows is not None:
            state_dict[prefix + "special_output_rows"] = (
                self.special_output_rows.detach()
            )
        return state_dict

    def forward(self, data: dict, data_samples=None, mode: str = "loss") -> dict:
        pixel_values = data["pixel_values"]
        if isinstance(pixel_values, list) or pixel_values.ndim == 5:
            if isinstance(pixel_values, list):
                pixel_values = [
                    x.unsqueeze(0) if x.ndim == 3 else x for x in pixel_values
                ]
            concat_images = torch.cat(
                [image.to(self.model.vision_model.dtype) for image in pixel_values],
                dim=0,
            )
        else:
            raise NotImplementedError("Unsupported pixel_values format")
        input_ids = data["input_ids"]
        position_ids = data["position_ids"]
        attention_mask = data["attention_mask"]
        labels = data["labels"]
        image_flags = torch.sum(concat_images, dim=(1, 2, 3)) != 0
        image_flags = image_flags.long()
        vp_overall_mask = data.get("vp_overall_mask", None)
        prompt_masks = data.get("prompt_masks", None)
        outputs = self._llm_forward(
            input_ids=input_ids,
            position_ids=position_ids,
            attention_mask=attention_mask,
            image_flags=image_flags,
            pixel_values=concat_images,
            labels=labels,
            use_cache=False,
            output_hidden_states=False,
            vp_overall_mask=vp_overall_mask,
            prompt_masks=prompt_masks,
            mem_embds=data.get("mem_embds", None),
        )
        return outputs

    def _llm_forward(
        self,
        pixel_values: torch.FloatTensor,
        input_ids: torch.LongTensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        image_flags: Optional[torch.LongTensor] = None,
        past_key_values: Optional[List[torch.FloatTensor]] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        vp_overall_mask: Optional[torch.Tensor] = None,
        prompt_masks: Optional[List[torch.Tensor]] = None,
        mem_embds: Optional[torch.Tensor] = None,
    ) -> Union[Tuple, CausalLMOutputWithPast]:
        return_dict = (
            return_dict
            if return_dict is not None
            else self.model.config.use_return_dict
        )
        image_flags = image_flags.squeeze(-1)
        input_embeds = self.model.language_model.get_input_embeddings()(
            input_ids
        ).clone()
        input_embeds = self._replace_special_input_rows(input_ids, input_embeds)
        vit_embeds = self.model.extract_feature(pixel_values)
        vit_embeds = vit_embeds.to(input_embeds.dtype)
        vit_embeds = vit_embeds[image_flags == 1]
        vit_batch_size = vit_embeds.shape[0]
        (B, N, C) = input_embeds.shape
        input_embeds = input_embeds.reshape(B * N, C)
        distributed = (
            torch.distributed.is_available() and torch.distributed.is_initialized()
        )
        is_rank0 = not distributed or torch.distributed.get_rank() == 0
        if is_rank0 and self._count % 100 == 0:
            print(
                f"dynamic ViT batch size: {vit_batch_size}, images per sample: {vit_batch_size / B}, dynamic token length: {N}"
            )
        self._count += 1
        visual_embeds = self._process_visual_prompts(
            vit_embeds, vp_overall_mask, prompt_masks, image_flags, C
        )
        input_embeds = self._embed_visual_features(
            input_embeds, input_ids, visual_embeds, B, N, C, mem_embds
        )
        input_embeds = input_embeds.reshape(B, N, C)
        if self.training and (not input_embeds.requires_grad):
            input_embeds.requires_grad_(True)
        self._last_final_hidden_state = None
        (decoder, output_embeddings) = self._get_causal_lm_components()
        outputs = decoder(
            inputs_embeds=input_embeds,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=False,
            return_dict=return_dict,
        )
        final_hidden_state = self._last_final_hidden_state
        if final_hidden_state is None:
            raise RuntimeError("Failed to capture the final LLM hidden state")
        if labels is not None:
            shift_labels = labels[..., 1:].contiguous()
            supervised = shift_labels.ne(-100)
            if not bool(supervised.any()):
                raise RuntimeError("Training sample contains no supervised tokens")
            supervised_hidden = final_hidden_state[..., :-1, :][supervised]
            supervised_labels = shift_labels[supervised].to(supervised_hidden.device)
            logits = output_embeddings(supervised_hidden)
            logits = self._replace_special_output_logits(supervised_hidden, logits)
            loss = CrossEntropyLoss()(logits.float(), supervised_labels)
        else:
            logits = output_embeddings(final_hidden_state)
            logits = self._replace_special_output_logits(final_hidden_state, logits)
            loss = None
        if not return_dict:
            output = (logits,) + outputs[1:]
            return (loss,) + output if loss is not None else output
        return CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=(final_hidden_state,),
            attentions=outputs.attentions,
        )

    def _process_visual_prompts(
        self,
        vit_embeds: torch.Tensor,
        vp_overall_mask: Optional[torch.Tensor],
        prompt_masks: Optional[List[torch.Tensor]],
        image_flags: torch.Tensor,
        embed_dim: int,
    ) -> torch.Tensor:
        if vp_overall_mask is None and prompt_masks is None:
            return vit_embeds.reshape(-1, embed_dim)
        else:
            assert vp_overall_mask is not None and prompt_masks is not None
        vp_embeds = []
        vp_overall_mask = vp_overall_mask.to(vit_embeds.device).bool()
        prompt_masks = [mask.to(vit_embeds.device).bool() for mask in prompt_masks]
        vp_overall_mask = vp_overall_mask[image_flags == 1]
        overall_tile_vit_embeds = vit_embeds[vp_overall_mask]
        vp_img_idx = 0
        for img_idx in range(len(vit_embeds)):
            vp_embeds.append(vit_embeds[img_idx].reshape(-1, embed_dim))
            if vp_overall_mask[img_idx]:
                tile_embeds = overall_tile_vit_embeds[vp_img_idx].reshape(-1, embed_dim)
                object_masks = prompt_masks[vp_img_idx]
                n_objects = len(object_masks)
                tile_embeds = tile_embeds.unsqueeze(0).repeat(n_objects, 1, 1)
                object_masks = object_masks.reshape(n_objects, -1)
                vp_embeds.append(tile_embeds[object_masks])
                vp_img_idx += 1
        return torch.cat(vp_embeds, dim=0)

    def _embed_visual_features(
        self,
        input_embeds: torch.Tensor,
        input_ids: torch.Tensor,
        visual_embeds: torch.Tensor,
        batch_size: int,
        seq_len: int,
        embed_dim: int,
        mem_embds: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        input_ids_flat = input_ids.reshape(batch_size * seq_len)
        selected = input_ids_flat == self.model.img_context_token_id
        try:
            input_embeds[selected] = visual_embeds
            if mem_embds is not None:
                mem_selected = input_ids_flat == self.mem_token_id
                B = batch_size
                L = mem_embds.shape[1]
                C = embed_dim
                num_mem_tokens = mem_selected.sum().item()
                if num_mem_tokens == B * (L + 2):
                    mem_indices = torch.where(mem_selected)[0].reshape(B, L + 2)
                    content_indices = mem_indices[:, 1:-1].reshape(-1)
                    input_embeds[content_indices] = mem_embds.reshape(-1, C).to(
                        input_embeds.dtype
                    )
                elif num_mem_tokens == B * L:
                    input_embeds[mem_selected] = mem_embds.reshape(-1, C).to(
                        input_embeds.dtype
                    )
                else:
                    raise ValueError(
                        f"Memory token mismatch: prompt has {num_mem_tokens} [MEM] tokens, but features are [B={B}, L={L}]. Expected {B * L} or {B * (L + 2)} tokens."
                    )
        except RuntimeError as e:
            input_ids_decoded = decode_tokens_with_counts(
                input_ids_flat.cpu().tolist(), self.tokenizer
            )
            print("--------------------------")
            print("".join(input_ids_decoded))
            print("--------------------------")
            raise ValueError(
                f"Incompatible shapes. {selected.sum()} vs {visual_embeds.shape[0]}"
            )
        return input_embeds

    def _compute_loss(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        shift_logits = logits[..., :-1, :].contiguous()
        shift_labels = labels[..., 1:].contiguous()
        loss_fct = CrossEntropyLoss(ignore_index=-100)
        shift_logits = shift_logits.view(
            -1, self.model.language_model.config.vocab_size
        )
        shift_labels = shift_labels.view(-1)
        shift_labels = shift_labels.to(shift_logits.device)
        return loss_fct(shift_logits, shift_labels)
