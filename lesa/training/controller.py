import torch
import torch.nn as nn
from mmengine.model import BaseModel
from xtuner.registry import BUILDER


class SelfAttentionBlock(nn.Module):
    def __init__(self, d_model, nhead, dim_feedforward, dropout=0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(
            d_model, nhead, dropout=dropout, batch_first=True
        )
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
        (attn_out, _) = self.attn(
            norm_x,
            norm_x,
            norm_x,
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )
        x = x + attn_out
        x = x + self.mlp(self.norm2(x))
        return x


class CrossAttentionBlock(nn.Module):
    def __init__(self, d_model, nhead, dim_feedforward, dropout=0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(
            d_model, nhead, dropout=dropout, batch_first=True
        )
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
        (attn_out, _) = self.attn(
            norm_x,
            context,
            context,
            key_padding_mask=context_padding_mask,
            need_weights=False,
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
        self.self_attn = SelfAttentionBlock(
            dim * 2, nhead, dim_feedforward * 2, dropout
        )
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
            nn.Linear(mid_dim, mid_dim // 2), nn.GELU(), nn.Linear(mid_dim // 2, 1)
        )

    def forward(self, x):
        x = x.transpose(1, 2)
        x = self.spatial_proj(x)
        x = x.transpose(1, 2)
        x = self.channel_proj(x)
        x = x.flatten(1)
        return self.mlp(x)


@BUILDER.register_module()
class LESATrainController(BaseModel):
    def __init__(
        self,
        hidden_dim,
        nhead=8,
        num_layers=2,
        dim_feedforward=512,
        dropout=0.1,
        memory_limits=(6, 4, 4, 1),
        memory_tokens_per_slot=32,
        keep_post_calibration_frames=True,
        process_all_training_frames=False,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.memory_limits = [int(limit) for limit in memory_limits]
        self.memory_tokens_per_slot = int(memory_tokens_per_slot)
        self.keep_post_calibration_frames = bool(keep_post_calibration_frames)
        self.process_all_training_frames = bool(process_all_training_frames)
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
        self.img_mem_attn = CrossAttentionBlock(
            hidden_dim, nhead, dim_feedforward, dropout
        )
        self.img_self_attn = SelfAttentionBlock(
            hidden_dim, nhead, dim_feedforward, dropout
        )
        self.state_update_attn = CrossAttentionBlock(
            hidden_dim, nhead, dim_feedforward, dropout
        )
        self.gate_self_attn = SelfAttentionBlock(
            hidden_dim, nhead, dim_feedforward, dropout
        )
        self.gate_proj = nn.Linear(hidden_dim, hidden_dim)
        self.calibrate_attn = CrossAttentionBlock(
            hidden_dim, nhead, dim_feedforward, dropout
        )
        self.calibrate_alpha_logit = nn.Parameter(torch.zeros(1))
        self.level_embed = nn.Parameter(torch.zeros(1, 4, hidden_dim))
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
        self.init_weights()

    def init_levels(self):
        return [[] for _ in range(len(self.memory_limits))]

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

    def init_memory_tokens(self, B, device, dtype):
        return self.aggregate_memory(self.init_levels(), B, device, dtype)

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

    def init_weights(self):
        nn.init.trunc_normal_(self.state_init, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.segment_embed, std=0.02)
        nn.init.trunc_normal_(self.img_resampler.queries, std=0.02)
        nn.init.trunc_normal_(self.level_embed, std=0.02)
        nn.init.xavier_uniform_(self.gate_proj.weight, gain=0.1)
        nn.init.zeros_(self.gate_proj.bias)
        for net in [self.done_predictor, self.presence_predictor]:
            for m in net.modules():
                if isinstance(m, nn.Linear):
                    nn.init.xavier_uniform_(m.weight)
                    nn.init.zeros_(m.bias)

    def init_context(
        self, action_embeds, expression_embeds, action_mask=None, expression_mask=None
    ):
        B = action_embeds.shape[0]
        state_tokens = self.state_init.expand(B, -1, -1)
        state_tokens = (
            state_tokens + self.pos_embed[:, :64, :] + self.segment_embed[:, 0:1, :]
        )
        L_act = action_embeds.shape[1]
        action_tokens = (
            action_embeds + self.pos_embed[:, :L_act, :] + self.segment_embed[:, 1:2, :]
        )
        L_exp = expression_embeds.shape[1]
        expression_tokens = (
            expression_embeds
            + self.pos_embed[:, :L_exp, :]
            + self.segment_embed[:, 2:3, :]
        )
        context = torch.cat([state_tokens, action_tokens, expression_tokens], dim=1)
        context_padding_mask = None
        if action_mask is not None or expression_mask is not None:
            state_m = torch.ones((B, 64), device=context.device, dtype=torch.bool)
            if action_mask is None:
                action_mask = torch.ones(
                    (B, L_act), device=context.device, dtype=torch.bool
                )
            if expression_mask is None:
                expression_mask = torch.ones(
                    (B, L_exp), device=context.device, dtype=torch.bool
                )
            full_mask = torch.cat([state_m, action_mask, expression_mask], dim=1)
            context_padding_mask = full_mask == 0
        for layer in self.initial_encoder:
            context = layer(context, key_padding_mask=context_padding_mask)
        return (context, context_padding_mask)

    def _build_mem_ctx(self, memory_levels):
        memory_context_list = []
        for i in range(len(memory_levels) - 1, -1, -1):
            for feat in memory_levels[i]:
                memory_context_list.append(feat + self.level_embed[:, i : i + 1, :])
        return torch.cat(memory_context_list, dim=1) if memory_context_list else None

    def step_forward(
        self, img_feat_raw, memory_levels, context, context_padding_mask=None
    ):
        B = img_feat_raw.shape[0]
        mem_ctx = self._build_mem_ctx(memory_levels)
        img_feat = img_feat_raw
        if mem_ctx is not None:
            img_feat = self.img_mem_attn(img_feat, mem_ctx)
            img_feat = self.img_self_attn(img_feat)
        state_prev = context[:, :64, :]
        prompts = context[:, 64:, :]
        prompt_mask = (
            context_padding_mask[:, 64:] if context_padding_mask is not None else None
        )
        if mem_ctx is not None:
            kv = torch.cat([mem_ctx, img_feat], dim=1)
        else:
            kv = img_feat
        h_prime_full = self.state_update_attn(state_prev, kv)
        h_prime = h_prime_full - state_prev
        z_input = torch.cat([state_prev, prompts], dim=1)
        z_mask = None
        if context_padding_mask is not None:
            state_m = torch.zeros((B, 64), device=context.device, dtype=torch.bool)
            z_mask = (
                torch.cat([state_m, prompt_mask], dim=1)
                if prompt_mask is not None
                else None
            )
        z = self.gate_self_attn(z_input, key_padding_mask=z_mask)
        z_h = z[:, :64, :]
        gate = torch.sigmoid(self.gate_proj(z_h))
        state_new = state_prev + gate * h_prime
        context = torch.cat([state_new, prompts], dim=1)
        done_logit = self.done_predictor(state_new)
        presence_logit = self.presence_predictor(state_new)
        compressed_feat = self.img_resampler(img_feat_raw)
        memory_levels = self._update_hierarchical_memory(memory_levels, compressed_feat)
        return (context, memory_levels, done_logit, presence_logit)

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
        action_tokens = (
            action_embeds + self.pos_embed[:, :L_act, :] + self.segment_embed[:, 1:2, :]
        )
        L_exp = expression_embeds.shape[1]
        expression_tokens = (
            expression_embeds
            + self.pos_embed[:, :L_exp, :]
            + self.segment_embed[:, 2:3, :]
        )
        prompts = torch.cat([action_tokens, expression_tokens], dim=1)
        prompt_mask = None
        if action_mask is not None or expression_mask is not None:
            if action_mask is None:
                action_mask = torch.ones((B, L_act), device=device, dtype=torch.bool)
            if expression_mask is None:
                expression_mask = torch.ones(
                    (B, L_exp), device=device, dtype=torch.bool
                )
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
            new_memory_levels = [list(M1)] + [
                [] for _ in range(len(self.memory_limits) - 1)
            ]
        if bar_M is not None:
            query = torch.cat([bar_h, bar_M], dim=1)
        else:
            query = bar_h
        n_state = bar_h.shape[1]
        refined = self.calibrate_attn(query, prompts, context_padding_mask=prompt_mask)
        state_new = refined[:, :n_state, :]
        if bar_M is not None:
            refined_M1 = refined[:, n_state:, :]
            new_memory_levels[0] = list(
                torch.split(refined_M1, self.memory_tokens_per_slot, dim=1)
            )
        new_context = torch.cat([state_new, prompts], dim=1)
        new_context_mask = None
        if prompt_mask is not None:
            state_m = torch.zeros((B, 64), device=device, dtype=torch.bool)
            new_context_mask = torch.cat([state_m, prompt_mask], dim=1)
        return (new_context, new_memory_levels, new_context_mask)

    def forward(
        self,
        memory_img_embeds,
        action_embeds,
        expression_embeds,
        action_mask=None,
        expression_mask=None,
        current_action_embeds=None,
        current_action_mask=None,
        calibrate_at=None,
    ):
        (B, N, L_img, C) = memory_img_embeds.shape
        if current_action_embeds is None:
            current_action_embeds = action_embeds
            current_action_mask = action_mask
        (context, context_padding_mask) = self.init_context(
            action_embeds, expression_embeds, action_mask, expression_mask
        )
        memory_levels = self.init_levels()
        all_done_logits = []
        all_presence_logits = []
        if calibrate_at is None:
            calibrate_at = []
        calibrate_at = sorted({int(t) for t in calibrate_at})
        if self.training and (not self.process_all_training_frames):
            min_count = max(1, N // 2, len(calibrate_at))
            num_to_process = torch.randint(min_count, N + 1, (1,)).item()
            mandatory = set(calibrate_at)
            if self.keep_post_calibration_frames and calibrate_at:
                mandatory.update(range(calibrate_at[-1] + 1, N))
            num_to_process = max(num_to_process, len(mandatory))
            candidates = [t for t in range(N) if t not in mandatory]
            extra_count = num_to_process - len(mandatory)
            if extra_count > 0:
                chosen = torch.randperm(len(candidates))[:extra_count].tolist()
                selected_indices = sorted(
                    list(mandatory) + [candidates[i] for i in chosen]
                )
            else:
                selected_indices = sorted(mandatory)
        else:
            selected_indices = list(range(N))
        calibrate_at_set = set(calibrate_at)
        for t in selected_indices:
            img_feat_raw = memory_img_embeds[:, t]
            (context, memory_levels, done_logit, presence_logit) = self.step_forward(
                img_feat_raw, memory_levels, context, context_padding_mask
            )
            all_done_logits.append(done_logit)
            all_presence_logits.append(presence_logit)
            if t in calibrate_at_set:
                (context, memory_levels, context_padding_mask) = self.calibrate(
                    context,
                    memory_levels,
                    current_action_embeds,
                    expression_embeds,
                    action_mask=current_action_mask,
                    expression_mask=expression_mask,
                    is_first=False,
                )
        memory_tokens = self.aggregate_memory(
            memory_levels, B, context.device, context.dtype
        )
        level_counts = [len(lvl) for lvl in memory_levels]
        done_logits = torch.cat(all_done_logits, dim=1)
        presence_logits = torch.cat(all_presence_logits, dim=1)
        done_scores = torch.sigmoid(done_logits)
        presence_scores = torch.sigmoid(presence_logits)
        return {
            "context": context,
            "done_scores": done_scores,
            "presence_scores": presence_scores,
            "done_logits": done_logits,
            "presence_logits": presence_logits,
            "trigger_scores": torch.maximum(done_scores, presence_scores),
            "trigger_logits": torch.maximum(done_logits, presence_logits),
            "memory_tokens": memory_tokens,
            "selected_indices": selected_indices,
            "level_counts": level_counts,
            "calibrate_at": calibrate_at,
            "post_calibration_indices": [
                index
                for index in selected_indices
                if calibrate_at and index > calibrate_at[-1]
            ],
        }
