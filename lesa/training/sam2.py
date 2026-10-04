import torch
from lesa.runtime.sam2 import SAM2


class SAM2TrainRunner(SAM2):
    def preprocess_image(self, image: torch.Tensor) -> torch.Tensor:
        image = image / 255.0
        img_mean = torch.tensor(self.img_mean, dtype=image.dtype, device=image.device)[
            :, None, None
        ]
        img_std = torch.tensor(self.img_std, dtype=image.dtype, device=image.device)[
            :, None, None
        ]
        image -= img_mean
        image /= img_std
        return image

    def inject_language_embd(self, sam_states, language_embd, nf_nobj=None):
        high_res_features = [
            x.permute(1, 2, 0).view(x.size(1), x.size(2), *s)
            for (x, s) in zip(
                sam_states["current_vision_feats"][:-1], sam_states["feat_sizes"][:-1]
            )
        ]
        B = sam_states["current_vision_feats"][-1].size(1)
        C = self.hidden_dim
        (H, W) = sam_states["feat_sizes"][-1]
        if self.sam2_model.directly_add_no_mem_embed:
            pix_feat_with_mem = (
                sam_states["current_vision_feats"][-1] + self.sam2_model.no_mem_embed
            )
            pix_feat_with_mem = pix_feat_with_mem.permute(1, 2, 0).view(B, C, H, W)
        else:
            raise NotImplementedError(
                "directly add no memory embedding is not implemented"
            )
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            (_, _, _, low_res_masks, high_res_masks, obj_ptr, _) = (
                self.sam2_model._forward_sam_heads(
                    backbone_features=pix_feat_with_mem,
                    point_inputs=None,
                    mask_inputs=None,
                    high_res_features=high_res_features,
                    multimask_output=self.sam2_model._use_multimask(
                        is_init_cond_frame=True, point_inputs=None
                    ),
                    language_embd=language_embd,
                )
            )
        if nf_nobj is not None:
            pred_masks = low_res_masks.squeeze(1)
            pred_masks = pred_masks.unflatten(0, nf_nobj)
        else:
            pred_masks = low_res_masks
        return pred_masks

    def get_sam2_embeddings(self, images, expand_size=1):
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            feats = self.sam2_model.forward_image(images)
        if expand_size > 1:
            for i, feat in enumerate(feats["backbone_fpn"]):
                feats["backbone_fpn"][i] = (
                    feat[:, None].expand(-1, expand_size, -1, -1, -1).flatten(0, 1)
                )
            for i, pos in enumerate(feats["vision_pos_enc"]):
                pos = pos[:, None].expand(-1, expand_size, -1, -1, -1).flatten(0, 1)
                feats["vision_pos_enc"][i] = pos
        (_, current_vision_feats, current_vision_pos_embeds, feat_sizes) = (
            self.sam2_model._prepare_backbone_features(feats)
        )
        return {
            "current_vision_feats": current_vision_feats,
            "current_vision_pos_embeds": current_vision_pos_embeds,
            "feat_sizes": feat_sizes,
        }

    def get_sam2_feats(self, images):
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            feats = self.sam2_model.forward_image(images)
        return feats

    def get_sam2_states_from_feats(self, feats, expand_size=1):
        if expand_size > 1:
            for i, feat in enumerate(feats["backbone_fpn"]):
                feats["backbone_fpn"][i] = (
                    feat[:, None].expand(-1, expand_size, -1, -1, -1).flatten(0, 1)
                )
            for i, pos in enumerate(feats["vision_pos_enc"]):
                pos = pos[:, None].expand(-1, expand_size, -1, -1, -1).flatten(0, 1)
                feats["vision_pos_enc"][i] = pos
        (_, current_vision_feats, current_vision_pos_embeds, feat_sizes) = (
            self.sam2_model._prepare_backbone_features(feats)
        )
        return {
            "current_vision_feats": current_vision_feats,
            "current_vision_pos_embeds": current_vision_pos_embeds,
            "feat_sizes": feat_sizes,
        }

    def temporal_language_embd(self, sam_states, language_embeds, frames_per_batch):
        if len(language_embeds) != len(frames_per_batch):
            raise ValueError(
                f"language_embeds and frames_per_batch must have the same length, got {len(language_embeds)} and {len(frames_per_batch)}"
            )
        model = self.sam2_model
        output_masks = []
        frame_offset = 0
        for seed_embed, num_frames in zip(language_embeds, frames_per_batch):
            if num_frames <= 0:
                continue
            sample_output_dict = {
                "cond_frame_outputs": {},
                "non_cond_frame_outputs": {},
            }
            language_embd = seed_embed.unsqueeze(0)
            for local_frame_idx in range(num_frames):
                global_frame_idx = frame_offset + local_frame_idx
                current_vision_feats = [
                    feat[:, global_frame_idx : global_frame_idx + 1]
                    for feat in sam_states["current_vision_feats"]
                ]
                current_vision_pos_embeds = [
                    pos[:, global_frame_idx : global_frame_idx + 1]
                    for pos in sam_states["current_vision_pos_embeds"]
                ]
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    current_out = model.track_step(
                        frame_idx=local_frame_idx,
                        is_init_cond_frame=local_frame_idx == 0,
                        current_vision_feats=current_vision_feats,
                        current_vision_pos_embeds=current_vision_pos_embeds,
                        feat_sizes=sam_states["feat_sizes"],
                        point_inputs=None,
                        mask_inputs=None,
                        output_dict=sample_output_dict,
                        num_frames=num_frames,
                        track_in_reverse=False,
                        run_mem_encoder=True,
                        language_embd=language_embd,
                    )
                storage_key = (
                    "cond_frame_outputs"
                    if local_frame_idx == 0
                    else "non_cond_frame_outputs"
                )
                sample_output_dict[storage_key][local_frame_idx] = current_out
                output_masks.append(current_out["pred_masks"])
            frame_offset += num_frames
        if frame_offset != sam_states["current_vision_feats"][-1].shape[1]:
            raise ValueError(
                f"Temporal SAM2 frame count does not match image features: {frame_offset} vs {sam_states['current_vision_feats'][-1].shape[1]}"
            )
        return torch.cat(output_masks, dim=0)

    def forward(self, batch):
        raise NotImplementedError
