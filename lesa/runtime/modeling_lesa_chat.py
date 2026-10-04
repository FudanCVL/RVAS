# --------------------------------------------------------
# InternVL
# Copyright (c) 2024 OpenGVLab
# Licensed under The MIT License [see LICENSE for details]
# --------------------------------------------------------

import warnings
import re
from typing import Optional

import torchvision.transforms as T
from torchvision.transforms.functional import InterpolationMode

import torch.utils.checkpoint
import transformers

from .modeling_internlm2 import InternLM2ForCausalLM
from .modeling_phi3 import Phi3ForCausalLM
from torch import nn
from transformers import GenerationConfig, LlamaForCausalLM, Qwen2ForCausalLM
from transformers.modeling_utils import PreTrainedModel
from transformers.utils import logging
from transformers import StoppingCriteriaList, StoppingCriteria

from .configuration_sa2va_chat import Sa2VAChatConfig
from .modeling_intern_vit import InternVisionModel, has_flash_attn

from .sam2 import SAM2
from .templates import PROMPT_TEMPLATE
from .prompts import ANALYSIS_PROMPT, PLANNING_PROMPT, SEGMENTATION_PROMPT

import numpy as np
from torchvision.transforms.functional import to_pil_image

from types import MethodType
import torch.nn.functional as F

try:
    from .flash_attention import FlashAttention

    has_flash_attn = True
except:
    print('FlashAttention is not installed.')
    has_flash_attn = False

logger = logging.get_logger(__name__)


def version_cmp(v1, v2, op='eq'):
    import operator

    from packaging import version

    op_func = getattr(operator, op)
    return op_func(version.parse(v1), version.parse(v2))


class StopWordStoppingCriteria(StoppingCriteria):
    """StopWord stopping criteria."""

    def __init__(self, tokenizer, stop_word):
        self.tokenizer = tokenizer
        self.stop_word = stop_word
        self.length = len(self.stop_word)

    def __call__(self, input_ids, *args, **kwargs) -> bool:
        cur_text = self.tokenizer.decode(input_ids[0])
        cur_text = cur_text.replace('\r', '').replace('\n', '')
        return cur_text[-self.length :] == self.stop_word


def get_stop_criteria(
    tokenizer,
    stop_words=[],
):
    stop_criteria = StoppingCriteriaList()
    for word in stop_words:
        stop_criteria.append(StopWordStoppingCriteria(tokenizer, word))
    return stop_criteria


class DirectResize:
    def __init__(self, target_length: int) -> None:
        self.target_length = target_length

    def apply_image(self, image: np.ndarray) -> np.ndarray:
        """
        Expects a numpy array with shape HxWxC in uint8 format.
        """
        img = to_pil_image(image, mode='RGB')
        return np.array(img.resize((self.target_length, self.target_length)))


class SelfAttentionBlock(nn.Module):
    def __init__(self, d_model, nhead, dim_feedforward, dropout=0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x, key_padding_mask=None):
        norm_x = self.norm1(x)
        attn_out, _ = self.attn(
            norm_x, norm_x, norm_x, key_padding_mask=key_padding_mask, need_weights=False
        )
        x = x + attn_out
        x = x + self.mlp(self.norm2(x))
        return x


class CrossAttentionBlock(nn.Module):
    def __init__(self, d_model, nhead, dim_feedforward, dropout=0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x, context, context_padding_mask=None):
        norm_x = self.norm1(x)
        attn_out, _ = self.attn(
            norm_x, context, context, key_padding_mask=context_padding_mask, need_weights=False
        )
        x = x + attn_out
        x = x + self.mlp(self.norm2(x))
        return x


class ResamplerBlock(nn.Module):
    def __init__(self, d_model, nhead, dim_feedforward, dropout=0.0):
        super().__init__()
        self.cross_attn = CrossAttentionBlock(d_model, nhead, dim_feedforward, dropout)
        self.self_attn = SelfAttentionBlock(d_model, nhead, dim_feedforward, dropout)

    def forward(self, q, x):
        q = self.cross_attn(q, x)
        q = self.self_attn(q)
        return q


class FeatureResampler(nn.Module):
    def __init__(self, num_queries, embed_dim, nhead, dim_feedforward, dropout=0.0):
        super().__init__()
        self.queries = nn.Parameter(torch.randn(1, num_queries, embed_dim))
        self.block = ResamplerBlock(embed_dim, nhead, dim_feedforward, dropout)

    def forward(self, x):
        B = x.shape[0]
        q = self.queries.expand(B, -1, -1)
        return self.block(q, x)


class MemoryMerger(nn.Module):
    def __init__(self, dim, nhead, dim_feedforward, dropout):
        super().__init__()
        self.self_attn = SelfAttentionBlock(dim * 2, nhead, dim_feedforward * 2, dropout)
        self.compressor = nn.Linear(dim * 2, dim)

    def forward(self, feat1, feat2):
        x = torch.cat([feat1, feat2], dim=-1)
        x = self.self_attn(x)
        return self.compressor(x)


class ScorePredictor(nn.Module):
    def __init__(self, hidden_dim, num_tokens=64):
        super().__init__()
        self.spatial_proj = nn.Linear(num_tokens, 8)
        self.channel_proj = nn.Linear(hidden_dim, hidden_dim // 4)
        mid_dim = 8 * (hidden_dim // 4)
        self.mlp = nn.Sequential(
            nn.Linear(mid_dim, mid_dim // 2), nn.GELU(), nn.Linear(mid_dim // 2, 1), nn.Sigmoid()
        )

    def forward(self, x):
        x = x.transpose(1, 2)
        x = self.spatial_proj(x)
        x = x.transpose(1, 2)
        x = self.channel_proj(x)
        x = x.flatten(1)
        return self.mlp(x)


class LESAVideoManager(nn.Module):
    def __init__(
        self,
        hidden_dim,
        nhead=8,
        num_layers=2,
        dim_feedforward=512,
        dropout=0.1,
        memory_limits=(6, 4, 4, 1),
        memory_tokens_per_slot=128,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.memory_limits = memory_limits
        self.memory_tokens_per_slot = memory_tokens_per_slot
        self.state_init = nn.Parameter(torch.randn(1, 64, hidden_dim))
        self.max_pos_len = 2048
        self.pos_embed = nn.Parameter(torch.zeros(1, self.max_pos_len, hidden_dim))
        self.segment_embed = nn.Parameter(torch.zeros(1, 3, hidden_dim))
        self.initial_encoder = nn.ModuleList(
            [
                SelfAttentionBlock(hidden_dim, nhead, dim_feedforward, dropout)
                for _ in range(num_layers)
            ]
        )
        self.img_mem_attn = CrossAttentionBlock(hidden_dim, nhead, dim_feedforward, dropout)
        self.img_self_attn = SelfAttentionBlock(hidden_dim, nhead, dim_feedforward, dropout)
        self.state_update_attn = CrossAttentionBlock(hidden_dim, nhead, dim_feedforward, dropout)
        self.gate_self_attn = SelfAttentionBlock(hidden_dim, nhead, dim_feedforward, dropout)
        self.gate_proj = nn.Linear(hidden_dim, hidden_dim)
        self.calibrate_attn = CrossAttentionBlock(hidden_dim, nhead, dim_feedforward, dropout)
        self.calibrate_alpha_logit = nn.Parameter(torch.zeros(1))
        self.level_embed = nn.Parameter(torch.zeros(1, len(self.memory_limits), hidden_dim))

        self.mem_fc = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Dropout(0.0),
        )

        self.img_resampler = FeatureResampler(
            num_queries=self.memory_tokens_per_slot,
            embed_dim=hidden_dim,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
        )
        self.memory_merger = MemoryMerger(hidden_dim, nhead, dim_feedforward, dropout)
        self.done_predictor = ScorePredictor(hidden_dim)
        self.presence_predictor = ScorePredictor(hidden_dim)

        nn.init.xavier_uniform_(self.gate_proj.weight, gain=0.1)
        nn.init.zeros_(self.gate_proj.bias)

    def _update_hierarchical_memory(self, levels, new_feat):
        levels[0].append(new_feat)

        for i in range(len(self.memory_limits) - 1):
            if len(levels[i]) > self.memory_limits[i]:
                f1 = levels[i].pop(0)
                f2 = levels[i].pop(0)
                merged = self.memory_merger(f1, f2)
                levels[i + 1].append(merged)
            else:
                break

        last_idx = len(self.memory_limits) - 1
        while len(levels[last_idx]) > self.memory_limits[last_idx]:
            f1 = levels[last_idx].pop(0)
            f2 = levels[last_idx].pop(0)
            merged = self.memory_merger(f1, f2)
            levels[last_idx].insert(0, merged)

        return levels

    def init_context(
        self, action_embeds, expression_embeds, action_mask=None, expression_mask=None
    ):
        B = action_embeds.shape[0]
        state_tokens = self.state_init.expand(B, -1, -1)
        state_tokens = state_tokens + self.pos_embed[:, :64, :] + self.segment_embed[:, 0:1, :]

        L_act = action_embeds.shape[1]
        action_tokens = action_embeds + self.pos_embed[:, :L_act, :] + self.segment_embed[:, 1:2, :]

        L_exp = expression_embeds.shape[1]
        expression_tokens = (
            expression_embeds + self.pos_embed[:, :L_exp, :] + self.segment_embed[:, 2:3, :]
        )

        context = torch.cat([state_tokens, action_tokens, expression_tokens], dim=1)

        context_padding_mask = None
        if action_mask is not None or expression_mask is not None:
            state_m = torch.ones((B, 64), device=context.device, dtype=torch.bool)
            if action_mask is None:
                action_mask = torch.ones((B, L_act), device=context.device, dtype=torch.bool)
            if expression_mask is None:
                expression_mask = torch.ones((B, L_exp), device=context.device, dtype=torch.bool)

            full_mask = torch.cat([state_m, action_mask, expression_mask], dim=1)
            context_padding_mask = full_mask == 0

        for layer in self.initial_encoder:
            context = layer(context, key_padding_mask=context_padding_mask)
        return context, context_padding_mask

    def _build_mem_ctx(self, memory_levels):
        memory_context_list = []
        for i in range(len(memory_levels) - 1, -1, -1):
            for feat in memory_levels[i]:
                memory_context_list.append(feat + self.level_embed[:, i : i + 1, :])
        return torch.cat(memory_context_list, dim=1) if memory_context_list else None

    def step_forward(self, img_feat_raw, memory_levels, context, context_padding_mask=None):
        """Update the controller state from the current frame and visual memory."""
        B = img_feat_raw.shape[0]
        mem_ctx = self._build_mem_ctx(memory_levels)

        img_feat = img_feat_raw
        if mem_ctx is not None:
            img_feat = self.img_mem_attn(img_feat, mem_ctx)
            img_feat = self.img_self_attn(img_feat)

        state_prev = context[:, :64, :]
        prompts = context[:, 64:, :]
        prompt_mask = context_padding_mask[:, 64:] if context_padding_mask is not None else None

        if mem_ctx is not None:
            kv = torch.cat([mem_ctx, img_feat], dim=1)
        else:
            kv = img_feat
        h_prime_full = self.state_update_attn(state_prev, kv)
        # Remove the attention block's residual before applying the gate.
        h_prime = h_prime_full - state_prev

        z_input = torch.cat([state_prev, prompts], dim=1)
        z_mask = None
        if context_padding_mask is not None:
            state_m = torch.zeros((B, 64), device=context.device, dtype=torch.bool)
            z_mask = torch.cat([state_m, prompt_mask], dim=1) if prompt_mask is not None else None
        z = self.gate_self_attn(z_input, key_padding_mask=z_mask)
        gate = torch.sigmoid(self.gate_proj(z[:, :64, :]))

        state_new = state_prev + gate * h_prime
        context = torch.cat([state_new, prompts], dim=1)

        done_score = self.done_predictor(state_new)
        presence_score = self.presence_predictor(state_new)

        compressed_feat = self.img_resampler(img_feat_raw)
        memory_levels = self._update_hierarchical_memory(memory_levels, compressed_feat)

        return context, memory_levels, done_score, presence_score

    def calibrate(
        self,
        context,
        memory_levels,
        action_embeds,
        expression_embeds,
        action_mask=None,
        expression_mask=None,
        is_first=False,
    ):
        B = action_embeds.shape[0]
        device = action_embeds.device

        L_act = action_embeds.shape[1]
        action_tokens = action_embeds + self.pos_embed[:, :L_act, :] + self.segment_embed[:, 1:2, :]
        L_exp = expression_embeds.shape[1]
        expression_tokens = (
            expression_embeds + self.pos_embed[:, :L_exp, :] + self.segment_embed[:, 2:3, :]
        )
        prompts = torch.cat([action_tokens, expression_tokens], dim=1)

        prompt_mask = None
        if action_mask is not None or expression_mask is not None:
            if action_mask is None:
                action_mask = torch.ones((B, L_act), device=device, dtype=torch.bool)
            if expression_mask is None:
                expression_mask = torch.ones((B, L_exp), device=device, dtype=torch.bool)
            prompt_mask = torch.cat([action_mask, expression_mask], dim=1) == 0

        h_init = (
            self.state_init.expand(B, -1, -1)
            + self.pos_embed[:, :64, :]
            + self.segment_embed[:, 0:1, :]
        )

        if is_first:
            bar_h = h_init
            bar_M = None
            new_memory_levels = [[] for _ in range(len(self.memory_limits))]
        else:
            alpha = torch.sigmoid(self.calibrate_alpha_logit)
            h_prev = context[:, :64, :]
            bar_h = alpha * h_prev + (1 - alpha) * h_init
            M1 = memory_levels[0]
            if len(M1) > 0:
                bar_M = torch.cat([f + self.level_embed[:, 0:1, :] for f in M1], dim=1)
            else:
                bar_M = None
            new_memory_levels = [list(M1)] + [[] for _ in range(len(self.memory_limits) - 1)]

        if bar_M is not None:
            query = torch.cat([bar_h, bar_M], dim=1)
        else:
            query = bar_h
        n_state = bar_h.shape[1]

        refined = self.calibrate_attn(query, prompts, context_padding_mask=prompt_mask)
        state_new = refined[:, :n_state, :]
        if bar_M is not None:
            refined_M1 = refined[:, n_state:, :]
            expected = len(new_memory_levels[0]) * self.memory_tokens_per_slot
            if refined_M1.shape[1] != expected:
                raise RuntimeError(
                    'calibrated M1 token count mismatch: '
                    f'got={refined_M1.shape[1]} expected={expected}'
                )
            new_memory_levels[0] = list(torch.split(refined_M1, self.memory_tokens_per_slot, dim=1))

        new_context = torch.cat([state_new, prompts], dim=1)
        new_context_mask = None
        if prompt_mask is not None:
            state_m = torch.zeros((B, 64), device=device, dtype=torch.bool)
            new_context_mask = torch.cat([state_m, prompt_mask], dim=1)
        return new_context, new_memory_levels, new_context_mask

    def aggregate_memory(self, memory_levels, B, device, dtype):
        fixed_memory_context = []
        for i in range(len(memory_levels) - 1, -1, -1):
            limit = self.memory_limits[i]
            lvl_feats = memory_levels[i]
            for feat in lvl_feats:
                fixed_memory_context.append(feat + self.level_embed[:, i : i + 1, :])
            num_pad = limit - len(lvl_feats)
            if num_pad > 0:
                pad = torch.zeros(
                    B,
                    num_pad * self.memory_tokens_per_slot,
                    self.hidden_dim,
                    device=device,
                    dtype=dtype,
                )
                fixed_memory_context.append(pad)

        mem_ctx_output = torch.cat(fixed_memory_context, dim=1)
        memory_tokens = self.mem_fc(mem_ctx_output)
        return memory_tokens


class LESAChatModel(PreTrainedModel):
    config_class = Sa2VAChatConfig
    main_input_name = 'pixel_values'
    base_model_prefix = 'language_model'
    _no_split_modules = [
        'InternVisionModel',
        'LlamaDecoderLayer',
        'InternLM2DecoderLayer',
        'Phi3DecoderLayer',
        'Qwen2DecoderLayer',
        'SAM2',
        'LESAVideoManager',
    ]
    _supports_flash_attn_2 = True
    supports_gradient_checkpointing = True

    def __init__(
        self, config: Sa2VAChatConfig, vision_model=None, language_model=None, use_flash_attn=True
    ):
        super().__init__(config)

        assert version_cmp(transformers.__version__, '4.37.0', 'ge')
        image_size = config.force_image_size or config.vision_config.image_size
        self.image_size = image_size
        patch_size = config.vision_config.patch_size
        self.patch_size = patch_size
        self.select_layer = config.select_layer
        self.template = config.template
        self.template = self.template.replace('-', '_')
        self.num_image_token = int((image_size // patch_size) ** 2 * (config.downsample_ratio**2))
        self.downsample_ratio = config.downsample_ratio
        self.ps_version = config.ps_version
        self.llm_arch_name = config.llm_config.architectures[0]

        use_flash_attn = use_flash_attn if has_flash_attn else False
        config.vision_config.use_flash_attn = True if use_flash_attn else False
        config.llm_config._attn_implementation = 'flash_attention_2' if use_flash_attn else 'eager'

        logger.info(f'num_image_token: {self.num_image_token}')
        logger.info(f'ps_version: {self.ps_version}')
        if vision_model is not None:
            self.vision_model = vision_model
        else:
            self.vision_model = InternVisionModel(config.vision_config)
        if language_model is not None:
            self.language_model = language_model
        else:
            if config.llm_config.architectures[0] == 'LlamaForCausalLM':
                self.language_model = LlamaForCausalLM(config.llm_config)
            elif config.llm_config.architectures[0] == 'InternLM2ForCausalLM':
                self.language_model = InternLM2ForCausalLM(config.llm_config)
            elif config.llm_config.architectures[0] == 'Phi3ForCausalLM':
                self.language_model = Phi3ForCausalLM(config.llm_config)
            elif config.llm_config.architectures[0] == 'Qwen2ForCausalLM':
                self.language_model = Qwen2ForCausalLM(config.llm_config)
            elif config.llm_config.architectures[0] == 'Qwen3ForCausalLM':
                assert transformers.__version__ >= '4.56.0', (
                    'Please upgrade transformers to >=4.56.0 for Qwen3 support.'
                )
                from transformers import Qwen3ForCausalLM

                self.language_model = Qwen3ForCausalLM(config.llm_config)
            else:
                raise NotImplementedError(
                    f'{config.llm_config.architectures[0]} is not implemented.'
                )

        vit_hidden_size = config.vision_config.hidden_size
        llm_hidden_size = config.llm_config.hidden_size

        self.mlp1 = nn.Sequential(
            nn.LayerNorm(vit_hidden_size * int(1 / self.downsample_ratio) ** 2),
            nn.Linear(vit_hidden_size * int(1 / self.downsample_ratio) ** 2, llm_hidden_size),
            nn.GELU(),
            nn.Linear(llm_hidden_size, llm_hidden_size),
        )

        self.img_context_token_id = None
        self.conv_template = PROMPT_TEMPLATE[self.template]
        self.template = self.conv_template
        if hasattr(config, 'system_message'):
            self.system_message = config.system_message
        self.grounding_encoder = SAM2()
        out_dim = self.grounding_encoder.hidden_dim
        in_dim = llm_hidden_size
        self.text_hidden_fcs = nn.Sequential(
            nn.Linear(in_dim, in_dim),
            nn.ReLU(inplace=True),
            nn.Linear(in_dim, out_dim),
            nn.Dropout(0.0),
        )

        video_dim = config.video_memory_hidden_dim
        self.video_manager = LESAVideoManager(
            hidden_dim=video_dim,
            nhead=8,
            num_layers=2,
            dim_feedforward=video_dim,
            dropout=0.1,
            memory_limits=config.memory_limits,
            memory_tokens_per_slot=config.memory_tokens_per_slot,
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

        self.init_prediction_config = False
        self.memory_levels = [[] for _ in self.video_manager.memory_limits]
        self.video_context = None
        self.video_context_mask = None


    def pixel_shuffle(self, x, scale_factor=0.5):
        n, w, h, c = x.size()
        x = x.view(n, w, int(h * scale_factor), int(c / scale_factor))
        x = x.permute(0, 2, 1, 3).contiguous()
        x = x.view(
            n, int(h * scale_factor), int(w * scale_factor), int(c / (scale_factor * scale_factor))
        )
        if self.ps_version == 'v1':
            warnings.warn(
                "In ps_version 'v1', the height and width have not been swapped back, "
                'which results in a transposed image.'
            )
        else:
            x = x.permute(0, 2, 1, 3).contiguous()
        return x

    def extract_feature(self, pixel_values):
        if self.select_layer == -1:
            vit_embeds = self.vision_model(
                pixel_values=pixel_values, output_hidden_states=False, return_dict=True
            ).last_hidden_state
        else:
            vit_embeds = self.vision_model(
                pixel_values=pixel_values, output_hidden_states=True, return_dict=True
            ).hidden_states[self.select_layer]
        vit_embeds = vit_embeds[:, 1:, :]

        h = w = int(vit_embeds.shape[1] ** 0.5)
        vit_embeds = vit_embeds.reshape(vit_embeds.shape[0], h, w, -1)
        vit_embeds = self.pixel_shuffle(vit_embeds, scale_factor=self.downsample_ratio)
        vit_embeds = vit_embeds.reshape(vit_embeds.shape[0], -1, vit_embeds.shape[-1])
        vit_embeds = self.mlp1(vit_embeds)
        return vit_embeds

    @property
    def lm_head(self):
        return self.language_model.get_output_embeddings()

    def get_input_embeddings(self):
        return self.language_model.get_input_embeddings()

    def get_output_embeddings(self):
        return self.language_model.get_output_embeddings()

    def calibrate(self, expression, action):
        device = self.device

        exp_inputs = self.tokenizer(expression, return_tensors='pt', padding=True).to(device)
        act_inputs = self.tokenizer(action, return_tensors='pt', padding=True).to(device)
        exp_embeds = self.language_model.get_input_embeddings()(exp_inputs.input_ids)
        act_embeds = self.language_model.get_input_embeddings()(act_inputs.input_ids)
        exp_embeds = self.expression_fc(exp_embeds)
        act_embeds = self.action_fc(act_embeds)

        is_first = (
            (getattr(self, 'video_context', None) is None)
            or (getattr(self, 'memory_levels', None) is None)
            or (sum(len(l) for l in self.memory_levels) == 0)
        )

        if is_first:
            self.memory_levels = [[] for _ in self.video_manager.memory_limits]
            self.video_context, self.video_context_mask = self.video_manager.init_context(
                act_embeds,
                exp_embeds,
                action_mask=act_inputs.attention_mask,
                expression_mask=exp_inputs.attention_mask,
            )
        else:
            self.video_context, self.memory_levels, self.video_context_mask = (
                self.video_manager.calibrate(
                    self.video_context,
                    self.memory_levels,
                    act_embeds,
                    exp_embeds,
                    action_mask=act_inputs.attention_mask,
                    expression_mask=exp_inputs.attention_mask,
                    is_first=False,
                )
            )

    def update(self, pixel_values):
        vit_embeds = self.extract_feature(pixel_values.to(self.device).to(self.torch_dtype))
        mem_embedding = self.img_fc(vit_embeds)

        self.video_context, self.memory_levels, done_score, presence_score = (
            self.video_manager.step_forward(
                mem_embedding, self.memory_levels, self.video_context, self.video_context_mask
            )
        )
        slot_counts = [len(lvl) for lvl in self.memory_levels]

        B = mem_embedding.shape[0]
        memory_tokens = self.video_manager.aggregate_memory(
            self.memory_levels, B, mem_embedding.device, mem_embedding.dtype
        )
        memory_tokens = self.mem_output_fc(memory_tokens)
        return memory_tokens, done_score, presence_score


    @torch.no_grad()
    def generate(
        self,
        pixel_values: Optional[torch.FloatTensor] = None,
        input_ids: Optional[torch.FloatTensor] = None,
        attention_mask: Optional[torch.LongTensor] = None,
        visual_features: Optional[torch.FloatTensor] = None,
        generation_config: Optional[GenerationConfig] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        prompt_masks=None,
        vp_overall_mask=None,
        mem_tokens=None,
        **generate_kwargs,
    ) -> torch.LongTensor:
        device = self.device
        assert self.img_context_token_id is not None

        if pixel_values is not None:
            if visual_features is not None:
                vit_embeds = visual_features
            else:
                if type(pixel_values) is list or pixel_values.ndim == 5:
                    if type(pixel_values) is list:
                        pixel_values = [x.unsqueeze(0) if x.ndim == 3 else x for x in pixel_values]
                    pixel_values = torch.cat(
                        [image.to(self.vision_model.dtype) for image in pixel_values], dim=0
                    )

                vit_embeds = self.extract_feature(pixel_values.to(device))
            image_flags = torch.sum(pixel_values, dim=(1, 2, 3)) != 0
            image_flags = image_flags.long()
            vit_embeds = vit_embeds[image_flags == 1]

            input_embeds = self.language_model.get_input_embeddings()(input_ids.to(device))
            B, N, C = input_embeds.shape
            input_embeds = input_embeds.reshape(B * N, C)

            if vp_overall_mask is not None and prompt_masks is not None:
                vp_embeds = []
                vp_overall_mask = vp_overall_mask.to(vit_embeds.device).bool()
                prompt_masks = [item.to(vit_embeds.device).bool() for item in prompt_masks]

                vp_overall_mask = vp_overall_mask[image_flags == 1]
                overall_tile_vit_embeds = vit_embeds[vp_overall_mask]

                i_vp_img = 0
                for i_img in range(len(vit_embeds)):
                    vp_embeds.append(vit_embeds[i_img].reshape(-1, C))
                    if vp_overall_mask[i_img]:
                        tile_vit_embeds = overall_tile_vit_embeds[i_vp_img].reshape(-1, C)
                        objects_prompt_masks = prompt_masks[i_vp_img]
                        n_obj = len(objects_prompt_masks)
                        tile_vit_embeds = tile_vit_embeds.unsqueeze(0).repeat(n_obj, 1, 1)
                        objects_prompt_masks = objects_prompt_masks.reshape(n_obj, -1)
                        vp_embeds.append(tile_vit_embeds[objects_prompt_masks])
                        i_vp_img += 1

                vp_embeds = torch.cat(vp_embeds, dim=0)
            else:
                vp_embeds = None

            input_ids = input_ids.reshape(B * N)
            selected = input_ids == self.img_context_token_id
            assert selected.sum() != 0
            if vp_embeds is None:
                input_embeds[selected] = vit_embeds.reshape(-1, C).to(input_embeds.device)
            else:
                if len(input_embeds[selected]) != len(vp_embeds.reshape(-1, C)):
                    print(
                        "Shape mismatch, selected is {}, vp embeds is {} !!!".format(
                            len(input_embeds[selected]), len(vp_embeds.reshape(-1, C))
                        )
                    )
                    min_tokens = min(len(input_embeds[selected]), len(vp_embeds.reshape(-1, C)))
                    input_embeds[selected][:min_tokens] = vp_embeds.reshape(-1, C)[:min_tokens].to(
                        input_embeds.device
                    )
                else:
                    input_embeds[selected] = vp_embeds.reshape(-1, C).to(input_embeds.device)

            input_embeds = input_embeds.reshape(B, N, C)
        else:
            input_embeds = self.language_model.get_input_embeddings()(input_ids)

        input_ids_flat = input_ids.reshape(-1)
        if (input_ids_flat == self.mem_token_id).sum() > 0:
            assert mem_tokens is not None, (
                "mem_tokens is required when [MEM] tokens are present in input_ids"
            )

        if mem_tokens is not None:
            B, N, C = input_embeds.shape
            input_embeds_flat = input_embeds.reshape(B * N, C)
            mem_selected = input_ids_flat == self.mem_token_id
            L = mem_tokens.shape[1]

            num_mem_tokens = mem_selected.sum().item()
            if num_mem_tokens == B * (L + 2):
                mem_indices = torch.where(mem_selected)[0].reshape(B, L + 2)
                content_indices = mem_indices[:, 1:-1].reshape(-1)
                input_embeds_flat[content_indices] = (
                    mem_tokens.reshape(-1, C).to(input_embeds.dtype).to(input_embeds.device)
                )
            elif num_mem_tokens == B * L:
                input_embeds_flat[mem_selected] = (
                    mem_tokens.reshape(-1, C).to(input_embeds.dtype).to(input_embeds.device)
                )
            else:
                raise ValueError(
                    f"Memory token mismatch: prompt has {num_mem_tokens} [MEM] tokens, "
                    f"but features are [B={B}, L={L}]. Expected {B * L} or {B * (L + 2)} tokens."
                )
            input_embeds = input_embeds_flat.reshape(B, N, C)

        outputs = self.language_model.generate(
            inputs_embeds=input_embeds,
            attention_mask=attention_mask.to(device),
            generation_config=generation_config,
            output_hidden_states=output_hidden_states,
            use_cache=True,
            **generate_kwargs,
        )

        return outputs

    def preparing_for_generation(self, tokenizer, max_new_tokens=2048, torch_dtype=torch.bfloat16):
        if not hasattr(self, 'tokenizer'):
            self.tokenizer = tokenizer
        self.bot_name = 'BOT'
        stop_words = []
        stop_words += self.template.get('STOP_WORDS', [])
        stop_criteria = get_stop_criteria(tokenizer=self.tokenizer, stop_words=stop_words)
        self.stop_criteria = stop_criteria

        default_generation_kwargs = dict(
            max_new_tokens=max_new_tokens,
            do_sample=False,
            eos_token_id=self.tokenizer.eos_token_id,
            pad_token_id=(
                self.tokenizer.pad_token_id
                if self.tokenizer.pad_token_id is not None
                else self.tokenizer.eos_token_id
            ),
        )

        self.gen_config = GenerationConfig(**default_generation_kwargs)
        self.language_model.generation_config = self.gen_config
        self.init_prediction_config = True
        self.torch_dtype = torch_dtype
        self.grounding_encoder.to(device=self.device, dtype=torch_dtype)
        self.extra_image_processor = DirectResize(
            target_length=1024,
        )
        self.min_dynamic_patch = self.config.min_dynamic_patch
        self.max_dynamic_patch = self.config.max_dynamic_patch
        self.use_thumbnail = self.config.use_thumbnail
        self.patch_token = self.num_image_token
        self.IMAGENET_MEAN = (0.485, 0.456, 0.406)
        self.IMAGENET_STD = (0.229, 0.224, 0.225)
        self.IMG_CONTEXT_TOKEN = '<IMG_CONTEXT>'
        self.IMG_START_TOKEN = '<img>'
        self.IMG_END_TOKEN = '</img>'

        self.transformer = T.Compose(
            [
                T.Lambda(lambda img: img.convert('RGB') if img.mode != 'RGB' else img),
                T.Resize(
                    (self.image_size, self.image_size), interpolation=InterpolationMode.BICUBIC
                ),
                T.ToTensor(),
                T.Normalize(mean=self.IMAGENET_MEAN, std=self.IMAGENET_STD),
            ]
        )
        self.VP_START_TOKEN = '<vp>'
        self.VP_END_TOKEN = '</vp>'

        if self.config.llm_config.architectures[0] == 'Phi3ForCausalLM':
            self.language_model.prepare_inputs_for_generation = MethodType(
                prepare_inputs_for_generation_phi3, self.language_model
            )

        img_context_token_id = tokenizer.convert_tokens_to_ids('<IMG_CONTEXT>')
        self.img_context_token_id = img_context_token_id
        self.seg_token_idx = tokenizer.convert_tokens_to_ids('[SEG]')
        self.mem_token_id = tokenizer.convert_tokens_to_ids('[MEM]')
        return

    def create_history_text(self, images, history_record):
        history_lines = []
        images_used = []

        all_frame_indices = sorted(history_record.keys(), reverse=True)
        top_two_indices = (
            set(all_frame_indices[:3]) if len(all_frame_indices) >= 3 else set(all_frame_indices)
        )
        top_seven_indices = (
            set(all_frame_indices[:7]) if len(all_frame_indices) >= 7 else set(all_frame_indices)
        )

        for frame_idx, record in history_record.items():
            if frame_idx not in top_seven_indices:
                continue
            parts = []
            if frame_idx in top_two_indices:
                parts.append(f"{{OBSERVATION: <image>}}")
                images_used.append(images[frame_idx])
            parts.append(f"{{RECORD: {record['record']}}}")
            parts.append(f"{{ACTION: {record['action']}}}")
            line = f"Frame-{frame_idx}: " + ", ".join(parts)
            history_lines.append(line.strip())
        history_text = "\n".join(history_lines)
        return history_text, images_used

    def _init_rvas_sam2_stream(self, video):
        """Build one causal SAM2 state for an entire RVAS video."""
        g_pixel_values = []
        for frame_image in video:
            g_image = self.extra_image_processor.apply_image(np.array(frame_image))
            g_pixel_values.append(torch.from_numpy(g_image).permute(2, 0, 1).contiguous())
        g_pixel_values = torch.stack(
            [self.grounding_encoder.preprocess_image(pixel) for pixel in g_pixel_values]
        ).to(self.torch_dtype)
        return self.grounding_encoder.get_sam2_embeddings(g_pixel_values)

    def _track_rvas_sam2_stream(
        self,
        sam2_state,
        frame_idx,
        language_embd,
        is_trigger_frame,
        ori_image_size,
        reverse=False,
        output_dict=None,
    ):
        if language_embd is None:
            return None
        sam2_model = self.grounding_encoder.sam2_model
        if output_dict is None:
            output_dict = sam2_state["output_dict"]
        _, _, current_vision_feats, current_vision_pos_embeds, feat_sizes = (
            sam2_model._get_image_feature(sam2_state, frame_idx, batch_size=1)
        )
        current_out = sam2_model.track_step(
            frame_idx=frame_idx,
            is_init_cond_frame=is_trigger_frame,
            current_vision_feats=current_vision_feats,
            current_vision_pos_embeds=current_vision_pos_embeds,
            feat_sizes=feat_sizes,
            point_inputs=None,
            mask_inputs=None,
            output_dict=output_dict,
            num_frames=sam2_state["num_frames"],
            track_in_reverse=reverse,
            run_mem_encoder=True,
            language_embd=language_embd.unsqueeze(0).unsqueeze(0),
        )
        storage_key = "cond_frame_outputs" if is_trigger_frame else "non_cond_frame_outputs"
        output_dict[storage_key][frame_idx] = current_out

        w, h = ori_image_size
        logits = F.interpolate(
            current_out["pred_masks"], size=(h, w), mode="bilinear", align_corners=False
        )
        return (logits.sigmoid() > 0.5).any(dim=0)[0].detach().cpu().numpy()

    def _revise_rvas_masks(self, sam2_state, frame_idx, seg_embedding, masks, image_size):
        reverse_outputs = {
            'cond_frame_outputs': {
                frame_idx: sam2_state['output_dict']['cond_frame_outputs'][frame_idx],
            },
            'non_cond_frame_outputs': {},
        }
        for previous_frame in range(
            frame_idx - 1, max(-1, frame_idx - self.config.lookback_frames - 1), -1
        ):
            masks[previous_frame] = self._track_rvas_sam2_stream(
                sam2_state,
                frame_idx=previous_frame,
                language_embd=seg_embedding,
                is_trigger_frame=False,
                ori_image_size=image_size,
                reverse=True,
                output_dict=reverse_outputs,
            )

    def predict_forward_rvas(
        self,
        video=None,
        expression=None,
        past_text='',
        tokenizer=None,
        processor=None,
        max_new_tokens=768,
    ):
        if not self.init_prediction_config:
            assert tokenizer
        self.preparing_for_generation(tokenizer=tokenizer, max_new_tokens=max_new_tokens)

        pixel_values = []
        ori_image_size = video[0].size
        for frame_idx, frame_image in enumerate(video):
            img = self.transformer(frame_image)
            pixel_values.append(img)

        pixel_values = torch.stack(pixel_values, dim=0).to(self.torch_dtype)
        num_image_tokens = self.patch_token
        num_frames = len(pixel_values)

        video_length = len(video)
        sam2_stream = self._init_rvas_sam2_stream(video)
        seg_embedding = None
        analysis_prompt = ANALYSIS_PROMPT.format(exp=expression)

        analysis_response = self.predict_forward(
            text=analysis_prompt,
            tokenizer=tokenizer,
        )
        analysis = analysis_response['prediction']
        predict_analysis = re.search(r"<analysis>(.*?)</analysis>", analysis, re.DOTALL)
        if not predict_analysis:
            predict_analysis = analysis.replace('<|im_end|>', '')
        else:
            predict_analysis = predict_analysis.group(1)

        frame_id = 0
        history_record = {}

        self.memory_levels = [[] for _ in self.video_manager.memory_limits]
        init_mem_tokens = self.video_manager.aggregate_memory(
            self.memory_levels, 1, self.device, self.torch_dtype
        )
        init_mem_tokens = self.mem_output_fc(init_mem_tokens)
        L = init_mem_tokens.shape[1]
        mem_expansion = "[MEM]" * (L + 2)

        history_text, history_images = self.create_history_text(video, history_record)
        history_text = "null" if not history_text else history_text
        mm_input_images = history_images.copy()
        mm_input_images.append(video[frame_id])

        planning_prompt = PLANNING_PROMPT.format(
            history=history_text,
            analysis=predict_analysis,
            expression=expression,
            c_frame=frame_id,
        ).replace('[MEM]', mem_expansion)

        planning_response = self.memory_predict_forward(
            video=mm_input_images,
            text=planning_prompt,
            tokenizer=tokenizer,
            mem_tokens=init_mem_tokens,
        )
        planning = planning_response['prediction']
        predicted_action = re.search(r"<ans>(.*?)</ans>", planning, re.DOTALL)
        predicted_action = predicted_action.group(1).strip() if predicted_action else "invalid"
        thinking = re.search(r"<think>(.*?)</think>", planning, re.DOTALL)
        thinking = thinking.group(1).strip() if thinking else "invalid"
        predicted_action = predicted_action.replace('[MEM]', '').strip() or "invalid"
        thinking = thinking.replace('[MEM]', '').strip() or "invalid"

        segmentation_prompt = SEGMENTATION_PROMPT.format(
            history=history_text,
            analysis=predict_analysis,
            expression=expression,
            c_frame=frame_id,
            plan_cot=thinking,
            plan_action=predicted_action,
        ).replace('[MEM]', mem_expansion)

        segmentation_response = self.memory_predict_forward(
            video=mm_input_images,
            text=segmentation_prompt,
            tokenizer=tokenizer,
            mem_tokens=init_mem_tokens,
            decode_masks=False,
        )

        segmentation = segmentation_response['prediction']
        prediction_embeddings = segmentation_response.get('prediction_embeddings')
        first_has_seg = prediction_embeddings is not None and prediction_embeddings.numel() > 0
        first_present = bool(re.search(r"Present\s*:\s*true\b", segmentation, re.IGNORECASE))
        first_is_trigger = first_has_seg and first_present
        if first_is_trigger:
            seg_embedding = prediction_embeddings[-1]
        else:
            seg_embedding = None
        first_frame_mask = self._track_rvas_sam2_stream(
            sam2_stream,
            frame_idx=0,
            language_embd=seg_embedding,
            is_trigger_frame=first_is_trigger,
            ori_image_size=ori_image_size,
        )

        self.calibrate(expression, predicted_action)
        history_record[frame_id] = {'record': thinking, 'action': predicted_action}
        frame_id += 1

        results = {0: predicted_action}
        mask_sequence = {0: first_frame_mask} if first_frame_mask is not None else {}
        steps_since_last_trigger = 0
        trigger_threshold = float(self.config.trigger_threshold)
        presence_on_threshold = float(self.config.presence_on_threshold)
        presence_off_threshold = float(self.config.presence_off_threshold)
        min_trigger_interval = int(self.config.min_trigger_interval)
        if not 0.0 <= presence_off_threshold < presence_on_threshold <= 1.0:
            raise ValueError("presence hysteresis requires 0 <= off < on <= 1")
        presence_latched = False
        presence_armed = False

        while frame_id < video_length:
            current_is_trigger = False
            current_pixel_values = pixel_values[frame_id].unsqueeze(0)
            memory_tokens, done_score, presence_score = self.update(current_pixel_values)
            steps_since_last_trigger += 1

            done_event = done_score.item() >= trigger_threshold
            presence_value = presence_score.item()
            trigger_score = max(done_score.item(), presence_value)
            controller_active = trigger_score >= trigger_threshold
            if presence_value <= presence_off_threshold:
                presence_latched = False
                presence_armed = True
            presence_onset = (
                presence_armed and not presence_latched and presence_value >= presence_on_threshold
            )
            should_trigger = controller_active and (done_event or presence_onset)
            actual_trigger = should_trigger and steps_since_last_trigger >= min_trigger_interval
            if actual_trigger:
                if presence_onset:
                    presence_latched = True
                history_text, history_images = self.create_history_text(video, history_record)
                history_text = "null" if not history_text else history_text

                L = memory_tokens.shape[1]
                mem_expansion = "[MEM]" * (L + 2)

                mm_input_images = history_images.copy()
                mm_input_images.append(video[frame_id])

                current_planning_prompt = PLANNING_PROMPT.format(
                    history=history_text,
                    analysis=predict_analysis,
                    expression=expression,
                    c_frame=frame_id,
                ).replace('[MEM]', mem_expansion)

                planning_response = self.memory_predict_forward(
                    video=mm_input_images,
                    text=current_planning_prompt,
                    tokenizer=tokenizer,
                    mem_tokens=memory_tokens,
                )
                planning = planning_response['prediction']

                predicted_action = re.search(r"<ans>(.*?)</ans>", planning, re.DOTALL)
                if not predicted_action:
                    predicted_action = re.search(r"<action>(.*?)</action>", planning, re.DOTALL)
                predicted_action = (
                    predicted_action.group(1).strip() if predicted_action else "invalid"
                )
                thinking = re.search(r"<think>(.*?)</think>", planning, re.DOTALL)
                thinking = thinking.group(1).strip() if thinking else "invalid"
                predicted_action = predicted_action.replace('[MEM]', '').strip() or "invalid"
                thinking = thinking.replace('[MEM]', '').strip() or "invalid"

                current_segmentation_prompt = SEGMENTATION_PROMPT.format(
                    history=history_text,
                    analysis=predict_analysis,
                    expression=expression,
                    c_frame=frame_id,
                    plan_cot=thinking,
                    plan_action=predicted_action,
                ).replace('[MEM]', mem_expansion)

                segmentation_response = self.memory_predict_forward(
                    video=mm_input_images,
                    text=current_segmentation_prompt,
                    tokenizer=tokenizer,
                    mem_tokens=memory_tokens,
                    decode_masks=False,
                )
                segmentation = segmentation_response['prediction']
                prediction_embeddings = segmentation_response.get('prediction_embeddings')
                current_has_seg = (
                    prediction_embeddings is not None and prediction_embeddings.numel() > 0
                )
                current_present = bool(
                    re.search(r"Present\s*:\s*true\b", segmentation, re.IGNORECASE)
                )
                if current_has_seg and current_present:
                    seg_embedding = prediction_embeddings[-1]
                    current_is_trigger = True
                else:
                    seg_embedding = None

                history_record[frame_id] = {'record': thinking, 'action': predicted_action}

                self.calibrate(expression, predicted_action)
                results[frame_id] = predicted_action

                steps_since_last_trigger = 0

            current_mask = self._track_rvas_sam2_stream(
                sam2_stream,
                frame_idx=frame_id,
                language_embd=seg_embedding,
                is_trigger_frame=current_is_trigger,
                ori_image_size=ori_image_size,
            )
            if current_mask is not None:
                mask_sequence[frame_id] = current_mask
                if current_is_trigger and current_mask.any():
                    self._revise_rvas_masks(
                        sam2_stream, frame_id, seg_embedding, mask_sequence, ori_image_size
                    )

            frame_id += 1

        return {'mask_sequence': mask_sequence, 'results': results}


    def memory_predict_forward(
        self,
        image=None,
        video=None,
        text=None,
        past_text='',
        mask_prompts=None,
        tokenizer=None,
        processor=None,
        mem_tokens=None,
        decode_masks=True,
    ):
        if not self.init_prediction_config:
            assert tokenizer
            self.preparing_for_generation(tokenizer=tokenizer)

        if image is None and video is None and '<image>' not in past_text:
            text = text.replace('<image>', "")
            input_text = ''
            input_text += self.template['INSTRUCTION'].format(
                input=text, round=1, bot_name=self.bot_name
            )
            input_text = past_text + input_text
            ids = self.tokenizer.encode(input_text)
            ids = torch.tensor(ids).cuda().unsqueeze(0)

            attention_mask = torch.ones_like(ids, dtype=torch.bool)

            mm_inputs = {
                'pixel_values': None,
                'input_ids': ids,
                'attention_mask': attention_mask,
                'position_ids': None,
                'past_key_values': None,
                'labels': None,
                'prompt_masks': None,
                'vp_overall_mask': None,
                'mem_tokens': mem_tokens,
            }
            ret_masks = []
        else:
            input_dict = {}
            if video is not None:
                pixel_values = []
                extra_pixel_values = []
                ori_image_size = video[0].size
                for frame_idx, frame_image in enumerate(video):
                    g_image = np.array(frame_image)
                    g_image = self.extra_image_processor.apply_image(g_image)
                    g_image = torch.from_numpy(g_image).permute(2, 0, 1).contiguous()
                    extra_pixel_values.append(g_image)
                    if frame_idx < 6:
                        img = self.transformer(frame_image)
                        pixel_values.append(img)

                pixel_values = torch.stack(pixel_values, dim=0).to(self.torch_dtype)
                g_pixel_values = torch.stack(
                    [self.grounding_encoder.preprocess_image(pixel) for pixel in extra_pixel_values]
                ).to(self.torch_dtype)
                num_image_tokens = self.patch_token
                num_frames = len(pixel_values)

                input_dict['vp_overall_mask'] = None
            else:
                ori_image_size = image.size

                g_image = np.array(image)
                g_image = self.extra_image_processor.apply_image(g_image)
                g_pixel_values = (
                    torch.from_numpy(g_image).permute(2, 0, 1).contiguous().to(self.torch_dtype)
                )
                extra_pixel_values = [g_pixel_values]
                g_pixel_values = torch.stack(
                    [self.grounding_encoder.preprocess_image(pixel) for pixel in extra_pixel_values]
                ).to(self.torch_dtype)

                images = dynamic_preprocess(
                    image,
                    self.min_dynamic_patch,
                    self.max_dynamic_patch,
                    self.image_size,
                    self.use_thumbnail,
                )

                if mask_prompts is not None:
                    vp_overall_mask = torch.Tensor([False] * (len(images) - 1) + [True])
                    input_dict['vp_overall_mask'] = vp_overall_mask
                else:
                    input_dict['vp_overall_mask'] = None

                pixel_values = [self.transformer(image) for image in images]
                pixel_values = torch.stack(pixel_values).to(self.torch_dtype)
                num_image_tokens = pixel_values.shape[0] * self.patch_token
                num_frames = 1
            input_dict['g_pixel_values'] = g_pixel_values
            input_dict['pixel_values'] = pixel_values

            if mask_prompts is not None:
                mask_prompts = [torch.Tensor(item).to(pixel_values.device) for item in mask_prompts]
                mask_prompts = [
                    F.interpolate(
                        item.unsqueeze(0),
                        size=(
                            int(self.image_size // self.patch_size * self.downsample_ratio),
                            int(self.image_size // self.patch_size * self.downsample_ratio),
                        ),
                        mode='nearest',
                    ).squeeze(0)
                    for item in mask_prompts
                ]
                region_pixels = []
                for mask_prompt in mask_prompts[0]:
                    region_pixels.append(mask_prompt.bool().to(torch.int64).sum())

                vp_token_str = '\nThere are {} part regions in the picture: '.format(
                    len(mask_prompts[0])
                )
                for i in range(len(mask_prompts[0])):
                    vp_token_str = (
                        vp_token_str
                        + f"region{i + 1}"
                        + self.VP_START_TOKEN
                        + self.IMG_CONTEXT_TOKEN * region_pixels[i]
                        + self.VP_END_TOKEN
                    )
                    if i == len(mask_prompts[0]) - 1:
                        vp_token_str = vp_token_str + '.\n'
                    else:
                        vp_token_str = vp_token_str + ', '
            else:
                vp_token_str = ''

            image_token_str = (
                f'{self.IMG_START_TOKEN}'
                f'{self.IMG_CONTEXT_TOKEN * num_image_tokens}'
                f'{self.IMG_END_TOKEN}'
            )
            image_token_str = [image_token_str for _ in range(num_frames)]

            ret_masks = []

            if '<image>' in text or mask_prompts is not None:
                assert past_text is None or len(past_text) == 0
            assert len(image_token_str) == text.count('<image>'), (
                f"Number of <image> tokens ({text.count('<image>')}) does not match number of image_token_str ({len(image_token_str)}), text={text}"
            )
            split_parts = text.split('<image>')
            merged = []
            for i in range(len(image_token_str)):
                merged.append(split_parts[i])
                merged.append(image_token_str[i])
            merged.append(split_parts[-1])
            text = ''.join(merged)

            input_text = ''
            input_text += self.template['INSTRUCTION'].format(
                input=text, round=1, bot_name=self.bot_name
            )
            input_text = past_text + input_text
            ids = self.tokenizer.encode(input_text)
            ids = torch.tensor(ids).cuda().unsqueeze(0)

            attention_mask = torch.ones_like(ids, dtype=torch.bool)

            mm_inputs = {
                'pixel_values': input_dict['pixel_values'],
                'input_ids': ids,
                'attention_mask': attention_mask,
                'position_ids': None,
                'past_key_values': None,
                'labels': None,
                'prompt_masks': mask_prompts,
                'vp_overall_mask': input_dict['vp_overall_mask'],
                'mem_tokens': mem_tokens,
            }

        generate_output = self.generate(
            **mm_inputs,
            generation_config=self.gen_config,
            streamer=None,
            bos_token_id=self.tokenizer.bos_token_id,
            stopping_criteria=self.stop_criteria,
            output_hidden_states=True,
            return_dict_in_generate=True,
        )
        predict = self.tokenizer.decode(
            generate_output.sequences[0], skip_special_tokens=False
        ).strip()

        if image is None and video is None and '<image>' not in past_text:
            return {
                'prediction': predict,
                'prediction_masks': ret_masks,
            }

        hidden_states = generate_output.hidden_states
        last_hidden_states = [item[-1][0] for item in hidden_states]
        last_hidden_states = torch.cat(last_hidden_states, dim=0)
        seg_hidden_states = get_seg_hidden_states(
            last_hidden_states, generate_output.sequences[0][:-1], seg_id=self.seg_token_idx
        )
        all_seg_hidden_states = self.text_hidden_fcs(seg_hidden_states)
        if not decode_masks:
            return {
                'prediction': predict,
                'prediction_masks': ret_masks,
                'prediction_embeddings': all_seg_hidden_states,
            }

        for seg_hidden_states in all_seg_hidden_states:
            seg_hidden_states = seg_hidden_states.unsqueeze(0)
            g_pixel_values = input_dict['g_pixel_values']
            sam_states = self.grounding_encoder.get_sam2_embeddings(g_pixel_values)
            pred_masks = self.grounding_encoder.language_embd_inference(
                sam_states, [seg_hidden_states] * num_frames
            )
            w, h = ori_image_size
            masks = F.interpolate(pred_masks, size=(h, w), mode='bilinear', align_corners=False)
            masks = masks[:, 0]
            masks = masks.sigmoid() > 0.5
            masks = masks.cpu().numpy()
            ret_masks.append(masks)

        return {
            'prediction': predict,
            'prediction_masks': ret_masks,
        }

    def predict_forward(
        self,
        image=None,
        video=None,
        text=None,
        past_text='',
        mask_prompts=None,
        tokenizer=None,
        processor=None,
    ):
        if not self.init_prediction_config:
            assert tokenizer
            self.preparing_for_generation(tokenizer=tokenizer)

        if image is None and video is None and '<image>' not in past_text:
            text = text.replace('<image>', "")
            input_text = ''
            input_text += self.template['INSTRUCTION'].format(
                input=text, round=1, bot_name=self.bot_name
            )
            input_text = past_text + input_text
            ids = self.tokenizer.encode(input_text)
            ids = torch.tensor(ids).cuda().unsqueeze(0)

            attention_mask = torch.ones_like(ids, dtype=torch.bool)

            mm_inputs = {
                'pixel_values': None,
                'input_ids': ids,
                'attention_mask': attention_mask,
                'position_ids': None,
                'past_key_values': None,
                'labels': None,
                'prompt_masks': None,
                'vp_overall_mask': None,
            }
            ret_masks = []
        else:
            input_dict = {}
            if video is not None:
                pixel_values = []
                extra_pixel_values = []
                ori_image_size = video[0].size
                for frame_idx, frame_image in enumerate(video):
                    g_image = np.array(frame_image)
                    g_image = self.extra_image_processor.apply_image(g_image)
                    g_image = torch.from_numpy(g_image).permute(2, 0, 1).contiguous()
                    extra_pixel_values.append(g_image)
                    if frame_idx < 6:
                        img = self.transformer(frame_image)
                        pixel_values.append(img)

                pixel_values = torch.stack(pixel_values, dim=0).to(self.torch_dtype)
                g_pixel_values = torch.stack(
                    [self.grounding_encoder.preprocess_image(pixel) for pixel in extra_pixel_values]
                ).to(self.torch_dtype)
                num_image_tokens = self.patch_token
                num_frames = len(pixel_values)

                input_dict['vp_overall_mask'] = None
            else:
                ori_image_size = image.size

                g_image = np.array(image)
                g_image = self.extra_image_processor.apply_image(g_image)
                g_pixel_values = (
                    torch.from_numpy(g_image).permute(2, 0, 1).contiguous().to(self.torch_dtype)
                )
                extra_pixel_values = [g_pixel_values]
                g_pixel_values = torch.stack(
                    [self.grounding_encoder.preprocess_image(pixel) for pixel in extra_pixel_values]
                ).to(self.torch_dtype)

                images = dynamic_preprocess(
                    image,
                    self.min_dynamic_patch,
                    self.max_dynamic_patch,
                    self.image_size,
                    self.use_thumbnail,
                )

                if mask_prompts is not None:
                    vp_overall_mask = torch.Tensor([False] * (len(images) - 1) + [True])
                    input_dict['vp_overall_mask'] = vp_overall_mask
                else:
                    input_dict['vp_overall_mask'] = None

                pixel_values = [self.transformer(image) for image in images]
                pixel_values = torch.stack(pixel_values).to(self.torch_dtype)
                num_image_tokens = pixel_values.shape[0] * self.patch_token
                num_frames = 1
            input_dict['g_pixel_values'] = g_pixel_values
            input_dict['pixel_values'] = pixel_values

            if mask_prompts is not None:
                mask_prompts = [torch.Tensor(item).to(pixel_values.device) for item in mask_prompts]
                mask_prompts = [
                    F.interpolate(
                        item.unsqueeze(0),
                        size=(
                            int(self.image_size // self.patch_size * self.downsample_ratio),
                            int(self.image_size // self.patch_size * self.downsample_ratio),
                        ),
                        mode='nearest',
                    ).squeeze(0)
                    for item in mask_prompts
                ]
                region_pixels = []
                for mask_prompt in mask_prompts[0]:
                    region_pixels.append(mask_prompt.bool().to(torch.int64).sum())

                vp_token_str = '\nThere are {} part regions in the picture: '.format(
                    len(mask_prompts[0])
                )
                for i in range(len(mask_prompts[0])):
                    vp_token_str = (
                        vp_token_str
                        + f"region{i + 1}"
                        + self.VP_START_TOKEN
                        + self.IMG_CONTEXT_TOKEN * region_pixels[i]
                        + self.VP_END_TOKEN
                    )
                    if i == len(mask_prompts[0]) - 1:
                        vp_token_str = vp_token_str + '.\n'
                    else:
                        vp_token_str = vp_token_str + ', '
            else:
                vp_token_str = ''

            image_token_str = (
                f'{self.IMG_START_TOKEN}'
                f'{self.IMG_CONTEXT_TOKEN * num_image_tokens}'
                f'{self.IMG_END_TOKEN}'
            )
            image_token_str = [image_token_str for _ in range(num_frames)]

            ret_masks = []

            if '<image>' in text or mask_prompts is not None:
                assert past_text is None or len(past_text) == 0
            assert len(image_token_str) == text.count('<image>'), (
                f"Number of <image> tokens ({text.count('<image>')}) does not match number of image_token_str ({len(image_token_str)}), text={text}"
            )
            split_parts = text.split('<image>')
            merged = []
            for i in range(len(image_token_str)):
                merged.append(split_parts[i])
                merged.append(image_token_str[i])
            merged.append(split_parts[-1])
            text = ''.join(merged)

            input_text = ''
            input_text += self.template['INSTRUCTION'].format(
                input=text, round=1, bot_name=self.bot_name
            )
            input_text = past_text + input_text
            ids = self.tokenizer.encode(input_text)
            ids = torch.tensor(ids).cuda().unsqueeze(0)

            attention_mask = torch.ones_like(ids, dtype=torch.bool)

            mm_inputs = {
                'pixel_values': input_dict['pixel_values'],
                'input_ids': ids,
                'attention_mask': attention_mask,
                'position_ids': None,
                'past_key_values': None,
                'labels': None,
                'prompt_masks': mask_prompts,
                'vp_overall_mask': input_dict['vp_overall_mask'],
            }

        generate_output = self.generate(
            **mm_inputs,
            generation_config=self.gen_config,
            streamer=None,
            bos_token_id=self.tokenizer.bos_token_id,
            stopping_criteria=self.stop_criteria,
            output_hidden_states=True,
            return_dict_in_generate=True,
        )
        predict = self.tokenizer.decode(
            generate_output.sequences[0], skip_special_tokens=False
        ).strip()

        if image is None and video is None and '<image>' not in past_text:
            return {
                'prediction': predict,
                'prediction_masks': ret_masks,
            }

        hidden_states = generate_output.hidden_states
        last_hidden_states = [item[-1][0] for item in hidden_states]
        last_hidden_states = torch.cat(last_hidden_states, dim=0)
        seg_hidden_states = get_seg_hidden_states(
            last_hidden_states, generate_output.sequences[0][:-1], seg_id=self.seg_token_idx
        )
        all_seg_hidden_states = self.text_hidden_fcs(seg_hidden_states)

        for seg_hidden_states in all_seg_hidden_states:
            seg_hidden_states = seg_hidden_states.unsqueeze(0)
            g_pixel_values = input_dict['g_pixel_values']
            sam_states = self.grounding_encoder.get_sam2_embeddings(g_pixel_values)
            pred_masks = self.grounding_encoder.language_embd_inference(
                sam_states, [seg_hidden_states] * num_frames
            )
            w, h = ori_image_size
            masks = F.interpolate(pred_masks, size=(h, w), mode='bilinear', align_corners=False)
            masks = masks[:, 0]
            masks = masks.sigmoid() > 0.5
            masks = masks.cpu().numpy()
            ret_masks.append(masks)

        return {
            'prediction': predict,
            'prediction_masks': ret_masks,
        }


def get_seg_hidden_states(hidden_states, output_ids, seg_id):
    """Select generated [SEG] token states from the tail of the hidden sequence."""
    seg_mask = output_ids == seg_id
    n_out = len(seg_mask)
    if n_out == 0:
        return hidden_states[0:0]
    if hidden_states.shape[0] < n_out:
        raise ValueError(
            'not enough generated hidden states: '
            f'hidden={hidden_states.shape[0]}, output_ids={n_out}'
        )
    return hidden_states[-n_out:][seg_mask]


def find_closest_aspect_ratio(aspect_ratio, target_ratios, width, height, image_size):
    best_ratio_diff = float('inf')
    best_ratio = (1, 1)
    area = width * height
    for ratio in target_ratios:
        target_aspect_ratio = ratio[0] / ratio[1]
        ratio_diff = abs(aspect_ratio - target_aspect_ratio)
        if ratio_diff < best_ratio_diff:
            best_ratio_diff = ratio_diff
            best_ratio = ratio
        elif ratio_diff == best_ratio_diff:
            if area > 0.5 * image_size * image_size * ratio[0] * ratio[1]:
                best_ratio = ratio
    return best_ratio


def dynamic_preprocess(image, min_num=1, max_num=6, image_size=448, use_thumbnail=False):
    orig_width, orig_height = image.size
    aspect_ratio = orig_width / orig_height

    target_ratios = {
        (i, j)
        for n in range(min_num, max_num + 1)
        for i in range(1, n + 1)
        for j in range(1, n + 1)
        if i * j <= max_num and i * j >= min_num
    }
    target_ratios = sorted(target_ratios, key=lambda x: x[0] * x[1])

    target_aspect_ratio = find_closest_aspect_ratio(
        aspect_ratio, target_ratios, orig_width, orig_height, image_size
    )

    target_width = image_size * target_aspect_ratio[0]
    target_height = image_size * target_aspect_ratio[1]
    blocks = target_aspect_ratio[0] * target_aspect_ratio[1]

    resized_img = image.resize((target_width, target_height))
    processed_images = []
    for i in range(blocks):
        box = (
            (i % (target_width // image_size)) * image_size,
            (i // (target_width // image_size)) * image_size,
            ((i % (target_width // image_size)) + 1) * image_size,
            ((i // (target_width // image_size)) + 1) * image_size,
        )
        split_img = resized_img.crop(box)
        processed_images.append(split_img)
    assert len(processed_images) == blocks
    if use_thumbnail and len(processed_images) != 1:
        thumbnail_img = image.resize((image_size, image_size))
        processed_images.append(thumbnail_img)
    return processed_images


from transformers.cache_utils import Cache


def prepare_inputs_for_generation_phi3(
    self, input_ids, past_key_values=None, attention_mask=None, inputs_embeds=None, **kwargs
):
    if past_key_values is not None:
        if isinstance(past_key_values, Cache):
            cache_length = past_key_values.get_seq_length()
            past_length = past_key_values.seen_tokens
            max_cache_length = past_key_values.get_max_length()
        else:
            cache_length = past_length = past_key_values[0][0].shape[2]
            max_cache_length = None

        if attention_mask is not None and attention_mask.shape[1] > input_ids.shape[1]:
            input_ids = input_ids[:, -(attention_mask.shape[1] - past_length) :]
        elif past_length < input_ids.shape[1]:
            input_ids = input_ids[:, past_length:]

        if (
            max_cache_length is not None
            and attention_mask is not None
            and cache_length + input_ids.shape[1] > max_cache_length
        ):
            attention_mask = attention_mask[:, -max_cache_length:]

    position_ids = kwargs.get('position_ids', None)
    if attention_mask is not None and position_ids is None:
        position_ids = attention_mask.long().cumsum(-1) - 1
        position_ids.masked_fill_(attention_mask == 0, 1)
        if past_key_values:
            position_ids = position_ids[:, -input_ids.shape[1] :]

    if inputs_embeds is not None and (past_key_values is None or len(past_key_values) == 0):
        model_inputs = {'inputs_embeds': inputs_embeds}
    else:
        model_inputs = {'input_ids': input_ids}

    model_inputs.update(
        {
            'position_ids': position_ids,
            'past_key_values': past_key_values,
            'use_cache': kwargs.get('use_cache'),
            'attention_mask': attention_mask,
        }
    )
    return model_inputs
