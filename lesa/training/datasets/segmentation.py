import os
from typing import Literal
import hashlib
import torch
import numpy as np
import copy
import random
import pycocotools.mask as maskUtils
from lesa.data import load_annotations, load_masks
from .base import Sa2VABaseDataset
from .utils import (
    sam2_path_patch,
    get_video_frames,
    decode_masklet,
    opencvimg_to_pil,
    generate_fid_idx_dict,
    get_hw,
)
from lesa.runtime.prompts import SEGMENTATION_PROMPT

QuestionTemplate = SEGMENTATION_PROMPT
AnswerPositive = "Present: true. Segment: [SEG]."
AnswerNegative = "Present: false. Segment: null."


class SegmentationDataset(Sa2VABaseDataset):
    def __init__(
        self,
        image_folder,
        annotation_file,
        mask_file=None,
        list_file="train_list.txt",
        prompt_template=None,
        tokenizer=None,
        max_length=2048,
        special_tokens=None,
        arch_type: Literal["intern_vl", "qwen"] = "intern_vl",
        preprocessor=None,
        extra_image_processor=None,
        select_number=5,
        sampled_frames=5,
        sample_mask_num=3,
        empty_anchor_ratio: float = 2.0,
        min_empty_anchors: int = 1,
        empty_sampling_strategy: str = "uniform",
        dataset_type: Literal["default", "refytvos", "refsav"] = "default",
        p_history_drop: float = 0.2,
        p_history_frameid_noise: float = 0.3,
        frameid_noise_sigma: float = 2.0,
        frameid_noise_max_delta: int = 5,
        p_cot_null: float = 0.2,
        p_cot_invalid: float = 0.2,
        p_action_replace: float = 0.0,
        p_history_hide: float = 0.2,
        trigger_p_sigma: float = 5.0,
        controller_post_frames: int = 8,
        controller_only: bool = True,
        memory_content_tokens: int = 480,
        sampling_seed: int = 42,
        seg_rollout_frames: int = 1,
        question_template: str = None,
        **kwargs,
    ):
        super().__init__(
            tokenizer=tokenizer,
            prompt_template=prompt_template,
            max_length=max_length,
            special_tokens=special_tokens,
            arch_type=arch_type,
            preprocessor=preprocessor,
            extra_image_processor=extra_image_processor,
            **kwargs,
        )
        self.image_folder = image_folder
        self.dataset_type = dataset_type
        self.select_number = select_number
        self.sampled_frames = sampled_frames
        self.sample_mask_num = int(sample_mask_num)
        self.controller_only = bool(controller_only)
        self.empty_anchor_ratio = float(empty_anchor_ratio)
        self.min_empty_anchors = int(min_empty_anchors)
        self.empty_sampling_strategy = str(empty_sampling_strategy)
        if self.empty_sampling_strategy not in {"uniform", "near_foreground"}:
            raise ValueError(
                f"empty_sampling_strategy must be uniform or near_foreground, got {empty_sampling_strategy}"
            )
        assert annotation_file and tokenizer
        self.p_history_drop = float(p_history_drop)
        self.p_history_frameid_noise = float(p_history_frameid_noise)
        self.frameid_noise_sigma = float(frameid_noise_sigma)
        self.frameid_noise_max_delta = int(frameid_noise_max_delta)
        self.p_cot_null = float(p_cot_null)
        self.p_cot_invalid = float(p_cot_invalid)
        self.p_action_replace = float(p_action_replace)
        self.p_history_hide = float(p_history_hide)
        self.trigger_p_sigma = float(trigger_p_sigma)
        self.controller_post_frames = int(controller_post_frames)
        self.memory_content_tokens = int(memory_content_tokens)
        self.sampling_seed = int(sampling_seed)
        self.seg_rollout_frames = int(seg_rollout_frames)
        self.question_template = question_template or QuestionTemplate
        assert mask_file is not None
        assert "train" in list_file
        (vid2metaid, metas, mask_dict, action_datas, self.anchor_sampling_stats) = (
            self.json_file_preprocess(
                annotation_file, mask_file, list_file
            )
        )
        print(
            f"[LESA seg sampling] foreground_anchors={self.anchor_sampling_stats['foreground_anchors']} empty_anchors={self.anchor_sampling_stats['empty_anchors']} ratio={self.anchor_sampling_stats['empty_to_foreground']:.3f} strategy={self.empty_sampling_strategy}",
            flush=True,
        )
        self.video_infos = vid2metaid
        self.videos = list(self.video_infos.keys())
        self.mask_dict = mask_dict
        self.action_datas = action_datas
        self.text_data = metas
        self.mask_label_dict = self.calculate_mask_labels()
        self._all_actions = self.load_all_actions()

    def calculate_mask_labels(self):
        mask_label_dict = {}
        for vid_name, obj_dict in self.mask_dict.items():
            all_fids = set()
            for obj_id, frames in obj_dict.items():
                all_fids.update(frames.keys())
            fid_to_area = {}
            max_area = 0
            for fid in all_fids:
                rles = []
                for obj_id, frames in obj_dict.items():
                    rle = frames.get(fid)
                    if rle:
                        rles.append(rle)
                if not rles:
                    fid_to_area[fid] = 0
                    continue
                merged_rle = maskUtils.merge(rles)
                area = float(maskUtils.area(merged_rle))
                fid_to_area[fid] = area
                if area > max_area:
                    max_area = area
            labels = {}
            for fid, area in fid_to_area.items():
                if area <= 0:
                    labels[fid] = 0.0
                else:
                    ratio = area / max_area if max_area > 0 else 0
                    labels[fid] = 0.5 + 0.5 * ratio
            mask_label_dict[vid_name] = labels
        return mask_label_dict

    def real_len(self):
        return len(self.text_data)

    def __len__(self):
        return int(len(self.text_data) * self.repeats)

    def _meta_rng(self, video: str, exp_id: str, stream: str):
        payload = f"{self.sampling_seed}:{video}:{exp_id}:{stream}".encode("utf-8")
        seed = int.from_bytes(hashlib.sha256(payload).digest()[:8], "little")
        return np.random.default_rng(seed)

    def json_file_preprocess(self, annotation_file, mask_file, list_file):
        expression_datas, action_datas = load_annotations(annotation_file)
        with open(str(list_file), "r") as f:
            subset_videos = [line.strip() for line in f if line.strip()]
        train_expression_datas = {
            k: v for (k, v) in expression_datas.items() if k in subset_videos
        }
        mask_dict = load_masks(mask_file)
        metas = []
        anno_count = 0
        vid2metaid = {}
        sampling_stats = {"foreground_anchors": 0, "empty_anchors": 0}
        for vid_name in train_expression_datas:
            vid_express_data = train_expression_datas[vid_name]
            vid_frames = sorted(vid_express_data["frames"])
            vid_len = len(vid_frames)
            fg_frames = []
            bg_frames = []
            for frame_id in vid_frames:
                has_fg = False
                for obj_id, obj_masks in mask_dict[vid_name].items():
                    rle = obj_masks.get(frame_id)
                    if rle is None:
                        continue
                    decoded = maskUtils.decode(rle)
                    if decoded is not None and np.sum(decoded) > 0:
                        has_fg = True
                        break
                if has_fg:
                    fg_frames.append(frame_id)
                else:
                    bg_frames.append(frame_id)

            def _sample_frames(frame_list, k, rng):
                if len(frame_list) == 0 or k <= 0:
                    return []
                if len(frame_list) <= k:
                    return list(frame_list)
                return list(rng.choice(frame_list, k, replace=False))

            def _sample_empty_frames(frame_list, k, foreground_frames, rng):
                if self.empty_sampling_strategy == "uniform" or not foreground_frames:
                    return _sample_frames(frame_list, k, rng)
                foreground_idx = np.asarray(
                    [frame_to_idx[str(fid)] for fid in foreground_frames],
                    dtype=np.int64,
                )
                ranked = sorted(
                    frame_list,
                    key=lambda fid: min(
                        (abs(frame_to_idx[str(fid)] - fg_i) for fg_i in foreground_idx)
                    ),
                )
                hard_pool = ranked[: min(len(ranked), max(k * 4, k))]
                return _sample_frames(hard_pool, k, rng)

            exp_id_list = sorted(list(vid_express_data["expressions"].keys()))
            for exp_id in exp_id_list:
                actions = action_datas[vid_name][exp_id]["actions"]
                analysis = action_datas[vid_name][exp_id]["analysis"]
                exp_dict = vid_express_data["expressions"][exp_id]
                frame_to_idx = {
                    str(frame): idx for (idx, frame) in enumerate(vid_frames)
                }
                actions = [
                    action
                    for action in actions
                    if str(action.get("frame")) in frame_to_idx
                ]
                actions.sort(key=lambda action: frame_to_idx[str(action["frame"])])
                if not actions:
                    continue
                rng = self._meta_rng(vid_name, exp_id, "segmentation")
                sampled_fg_frames = _sample_frames(fg_frames, self.sample_mask_num, rng)
                n_empty = max(
                    self.min_empty_anchors,
                    int(round(self.sample_mask_num * self.empty_anchor_ratio)),
                )
                sampled_bg_frames = _sample_empty_frames(
                    bg_frames, n_empty, sampled_fg_frames, rng
                )
                sampled_frames = [(frame_id, False) for frame_id in sampled_fg_frames]
                sampled_frames += [(frame_id, True) for frame_id in sampled_bg_frames]
                for frame_id, anchor_is_empty in sampled_frames:
                    frame_idx = frame_to_idx[str(frame_id)]
                    current_action = None
                    for act in actions:
                        if frame_to_idx[str(act["frame"])] > frame_idx:
                            break
                        current_action = act
                    if current_action is None:
                        continue
                    meta = {}
                    meta["video"] = vid_name
                    meta["exp"] = exp_dict["exp"]
                    meta["mask_anno_id"] = 0
                    meta["obj_id"] = list(mask_dict[vid_name].keys())
                    anno_count += 1
                    meta["frames"] = vid_frames
                    meta["exp_id"] = exp_id
                    meta["frame_id"] = frame_id
                    meta["analysis"] = analysis
                    meta["action_id"] = str(current_action["frame"])
                    meta["anchor_is_empty"] = bool(anchor_is_empty)
                    next_action_idx = len(vid_frames)
                    for future_action in actions:
                        future_idx = frame_to_idx[str(future_action["frame"])]
                        if future_idx > frame_idx:
                            next_action_idx = future_idx
                            break
                    meta["seg_rollout_length"] = max(
                        1,
                        min(
                            len(vid_frames),
                            frame_idx + self.seg_rollout_frames,
                            next_action_idx,
                        )
                        - frame_idx,
                    )
                    meta["length"] = len(vid_frames)
                    metas.append(meta)
                    if anchor_is_empty:
                        sampling_stats["empty_anchors"] += 1
                    else:
                        sampling_stats["foreground_anchors"] += 1
                    if vid_name not in vid2metaid.keys():
                        vid2metaid[vid_name] = []
                    vid2metaid[vid_name].append(len(metas) - 1)
        foreground = sampling_stats["foreground_anchors"]
        sampling_stats["empty_to_foreground"] = (
            sampling_stats["empty_anchors"] / foreground if foreground else float("inf")
        )
        return (vid2metaid, metas, mask_dict, action_datas, sampling_stats)

    def distributed_sync_group_key(self, index):
        mapped_index = int(self._get_index_mapping()[index])
        return ("seg_rollout", int(self.text_data[mapped_index]["seg_rollout_length"]))

    def load_all_actions(self):
        if self.action_datas is None:
            return False
        action_pool = []
        for _vid in self.action_datas:
            for _exp_id in self.action_datas[_vid]:
                for _a in self.action_datas[_vid][_exp_id].get("actions", []):
                    v = _a.get("action")
                    if isinstance(v, (list, tuple)):
                        for x in v:
                            x = "" if x is None else str(x).strip()
                            if x:
                                action_pool.append(x)
                    else:
                        v = "" if v is None else str(v).strip()
                        if v:
                            action_pool.append(v)
        return action_pool

    def prepare_data(self, index):
        index = index % len(self.text_data)
        if self.text_data is not None:
            video_objects_infos = copy.deepcopy(self.text_data[index])
            data_dict = self.dataset_map_fn(
                video_objects_infos, select_k=self.sampled_frames
            )
        if data_dict is None:
            return None
        out_data_dict = {}
        if "masks" in data_dict and (not self.controller_only):
            out_data_dict["masks"] = data_dict["masks"]
        if data_dict.get("images", None) is not None:
            try:
                images = []
                for img_path in data_dict["images"]:
                    full_img_path = os.path.join(self.image_folder, img_path)
                    image = self._read_image(full_img_path)
                    if image is None:
                        raise Exception(f"Failed to read image: {full_img_path}")
                    images.append(image)
                image_data = self._process_multiple_images(images)
                out_data_dict.update(image_data)
                if not self.controller_only:
                    rollout_images = []
                    for img_path in data_dict.get(
                        "rollout_images", data_dict["images"]
                    ):
                        full_img_path = os.path.join(self.image_folder, img_path)
                        image = self._read_image(full_img_path)
                        if image is None:
                            raise Exception(
                                f"Failed to read rollout image: {full_img_path}"
                            )
                        rollout_images.append(image)
                    rollout_data = self._process_multiple_images(rollout_images)
                    if "g_pixel_values" not in rollout_data:
                        raise RuntimeError(
                            "rollout_images require extra_image_processor for SAM2"
                        )
                    out_data_dict["g_pixel_values"] = rollout_data["g_pixel_values"]
                else:
                    out_data_dict["g_pixel_values"] = None
                    out_data_dict["masks"] = None
                if "memory_images" in data_dict and data_dict["memory_images"]:
                    memory_images = []
                    for img_path in data_dict["memory_images"]:
                        full_img_path = os.path.join(self.image_folder, img_path)
                        image = self._read_image(full_img_path)
                        if image is None:
                            raise Exception(
                                f"Failed to read memory image: {full_img_path}"
                            )
                        memory_images.append(image)
                    memory_image_data = self._process_multiple_images(memory_images)
                    out_data_dict["memory_pixel_values"] = memory_image_data[
                        "pixel_values"
                    ]
                else:
                    out_data_dict["memory_pixel_values"] = None
                if "done_labels" in data_dict and data_dict["done_labels"]:
                    out_data_dict["done_labels"] = torch.tensor(
                        data_dict["done_labels"], dtype=torch.float32
                    )
                else:
                    out_data_dict["done_labels"] = None
                if "presence_label" in data_dict and data_dict["presence_label"]:
                    out_data_dict["presence_label"] = torch.tensor(
                        data_dict["presence_label"], dtype=torch.float32
                    )
                else:
                    out_data_dict["presence_label"] = None
                if "action_text" in data_dict:
                    out_data_dict["action_text"] = data_dict["action_text"]
                if "current_action_text" in data_dict:
                    out_data_dict["current_action_text"] = data_dict[
                        "current_action_text"
                    ]
                if "memory_calibrate_at" in data_dict:
                    out_data_dict["memory_calibrate_at"] = data_dict[
                        "memory_calibrate_at"
                    ]
                if "expression" in data_dict:
                    out_data_dict["expression"] = data_dict["expression"]
                num_frames = len(images)
                image_token_str = self._create_token_string(
                    image_data["num_image_tokens"], num_frames
                )
                conversations = self._process_conversations_for_encoding(
                    data_dict["conversations"], image_token_str, is_video=True
                )
                for conv in conversations:
                    if "[MEM]" in conv["input"]:
                        conv["input"] = conv["input"].replace(
                            "[MEM]", "[MEM]" * (self.memory_content_tokens + 2)
                        )
                if self.arch_type == "qwen" and "num_frame_tokens" in image_data:
                    conversations = self._expand_video_tokens(
                        conversations,
                        image_data["num_frame_tokens"],
                        image_data["num_image_tokens"],
                    )
                token_dict = self.get_inputid_labels(conversations)
                out_data_dict.update(token_dict)
            except Exception as e:
                print(f"Error processing images: {e}", flush=True)
                return None
        else:
            conversations = self._process_conversations_for_encoding(
                data_dict["conversations"], None, is_video=True
            )
            token_dict = self.get_inputid_labels(conversations)
            out_data_dict.update(token_dict)
            out_data_dict["pixel_values"] = torch.zeros(
                0, 3, self.image_size, self.image_size
            )
            out_data_dict["masks"] = None
        out_data_dict["type"] = "seg"
        return out_data_dict

    def extract_action_from_frames(self, vid, exp_id, frame):
        action_list = self.action_datas[vid][exp_id]["actions"]
        action_idx = [i["frame"] for i in action_list]
        action_idx.sort()
        for i, action_frame in enumerate(action_idx):
            if frame < action_frame:
                return (action_list[i - 1]["action"], action_list[i - 1]["cot"])
        return (action_list[-1]["action"], action_list[-1]["cot"])

    def dataset_map_fn(self, data_dict, select_k=5):
        video = data_dict["video"]
        exp_id = data_dict["exp_id"]
        current_frame = str(data_dict["frame_id"])
        actions = self.action_datas[video][exp_id]["actions"]
        frames_list = data_dict.get("frames", []) or []
        (frame_to_idx, int_to_fid) = generate_fid_idx_dict(frames_list)
        current_frame_idx = frame_to_idx[current_frame]
        images = []
        history_lines = []
        conversations = []
        masks = None

        def _sample_nearby_fid(
            fid: str, min_idx: int = 0, max_idx: int | None = None
        ) -> str:
            i0 = frame_to_idx.get(fid, None)
            if i0 is None:
                return fid
            md = max(0, int(self.frameid_noise_max_delta))
            if md <= 0:
                return fid
            delta = int(round(random.gauss(0.0, float(self.frameid_noise_sigma))))
            if delta == 0:
                delta = random.choice([-1, 1])
            delta = max(-md, min(md, delta))
            lower = max(0, min_idx)
            upper = (
                len(frames_list) - 1
                if max_idx is None
                else min(max_idx, len(frames_list) - 1)
            )
            if upper < lower:
                return str(frames_list[lower])
            i = min(max(lower, i0 + delta), upper)
            return str(frames_list[i])

        current_action_idx = [
            i
            for (i, act) in enumerate(actions)
            if str(act.get("frame")) == str(data_dict["action_id"])
        ][0]
        history_frames_with_image = []
        history_actions_with_image = []
        history_frames_further = []
        history_actions_further = []
        if current_action_idx > 0:
            history_actions = list(
                actions[max(0, current_action_idx - 6) : current_action_idx]
            )
            if len(history_actions) > 0:
                kept_actions = []
                for act in history_actions:
                    if random.random() > self.p_history_drop:
                        kept_actions.append(act)
                if not kept_actions and history_actions:
                    kept_actions = [random.choice(history_actions)]
                history_actions = kept_actions
            memory_action_text = random.choice(history_actions[-1]["action"])
            last_visible_action_frame = str(history_actions[-1]["frame"])
            memory_start_idx = frame_to_idx[last_visible_action_frame] + 1
            image_actions = history_actions[-3:]
            previous_history_idx = 0
            for act in image_actions:
                frame_fid = act["frame"]
                noisy_fid = frame_fid
                if random.random() < self.p_history_frameid_noise:
                    noisy_fid = _sample_nearby_fid(
                        frame_fid,
                        min_idx=previous_history_idx,
                        max_idx=current_frame_idx - 1,
                    )
                history_frames_with_image.append(noisy_fid)
                history_actions_with_image.append(act)
                previous_history_idx = frame_to_idx[str(noisy_fid)]
            history_actions_further = history_actions[:-3]
            history_frames_further = [act["frame"] for act in history_actions_further]
        else:
            history_actions = []
            memory_action_text = "none"
            last_visible_action_frame = None
            memory_start_idx = 0
        assert len(history_actions_with_image) <= 3 and len(
            history_frames_with_image
        ) == len(history_actions_with_image)
        assert len(history_actions_further) <= 3 and len(history_frames_further) == len(
            history_actions_further
        )
        ci = frame_to_idx[current_frame]
        segment_indices = list(range(memory_start_idx, ci + 1))
        if len(segment_indices) > 31:
            segment_indices = (
                np.linspace(memory_start_idx, ci, 31).round().astype(int).tolist()
            )
        memory_fids = [str(frames_list[i]) for i in segment_indices]
        memory_calibrate_at = [len(memory_fids) - 1]
        next_action_idx = len(frames_list)
        for future_action in actions[current_action_idx + 1 :]:
            candidate = frame_to_idx.get(str(future_action.get("frame")))
            if candidate is not None and candidate > ci:
                next_action_idx = candidate
                break
        post_end = min(
            len(frames_list), ci + 1 + self.controller_post_frames, next_action_idx
        )
        memory_fids.extend(
            (str(frames_list[index]) for index in range(ci + 1, post_end))
        )
        memory_images = [os.path.join(video, f"{fid}.jpg") for fid in memory_fids]
        sigma = self.trigger_p_sigma
        action_t_indices = sorted(
            (
                frame_to_idx[str(action["frame"])]
                for action in actions
                if str(action.get("frame")) in frame_to_idx
            )
        )
        done_labels = []
        calibrate_position = memory_calibrate_at[0]
        for position, fid in enumerate(memory_fids):
            fid_idx = frame_to_idx[fid]
            candidates = action_t_indices
            if position > calibrate_position:
                candidates = [index for index in candidates if index > ci]
            if candidates:
                value = max(
                    (
                        np.exp(-((fid_idx - boundary) ** 2) / (2.0 * sigma * sigma))
                        for boundary in candidates
                    )
                )
            else:
                value = 0.0
            done_labels.append(float(value))
        vid_labels = self.mask_label_dict.get(video, {})
        presence_label = [vid_labels.get(fid, 0.0) for fid in memory_fids]
        images = history_frames_with_image + [current_frame]
        images = [os.path.join(video, f"{frame_name}.jpg") for frame_name in images]
        rollout_end = min(
            len(frames_list), ci + self.seg_rollout_frames, next_action_idx
        )
        rollout_fids = [str(frames_list[i]) for i in range(ci, rollout_end)]
        if not rollout_fids:
            rollout_fids = [current_frame]
        rollout_images = [
            os.path.join(video, f"{frame_name}.jpg") for frame_name in rollout_fids
        ]
        for act_id, act in enumerate(history_actions_further):
            frame_fid = history_frames_further[act_id]
            frame_idx = frame_to_idx[frame_fid]
            cot_text = act["cot"]
            history_action_text = random.choice(act["action"])
            if random.random() < self.p_action_replace:
                history_action_text = random.choice(self._all_actions)
            cot_draw = random.random()
            if cot_draw < self.p_cot_null:
                cot_text = "null"
            elif cot_draw < self.p_cot_null + self.p_cot_invalid:
                cot_text = "invalid"
            parts = []
            parts.append(f"{{RECORD: {cot_text}}}")
            parts.append(f"{{ACTION: {history_action_text}}}")
            line = f"Frame-{frame_idx}: " + ", ".join(parts)
            history_lines.append(line.strip())
        for act_id, act in enumerate(history_actions_with_image):
            frame_fid = history_frames_with_image[act_id]
            frame_idx = frame_to_idx[frame_fid]
            cot_text = act["cot"]
            history_action_text = random.choice(act["action"])
            if random.random() < self.p_action_replace:
                history_action_text = random.choice(self._all_actions)
            cot_draw = random.random()
            if cot_draw < self.p_cot_null:
                cot_text = "null"
            elif cot_draw < self.p_cot_null + self.p_cot_invalid:
                cot_text = "invalid"
            parts = []
            parts.append(f"{{OBSERVATION: <image>}}")
            parts.append(f"{{RECORD: {cot_text}}}")
            parts.append(f"{{ACTION: {history_action_text}}}")
            line = f"Frame-{frame_idx}: " + ", ".join(parts)
            history_lines.append(line.strip())
        history_text = "\n".join(history_lines)
        if len(history_text) == 0:
            history_text = "initializing"
        if random.random() < self.p_history_hide:
            history_text = "null"
            images = images[-1:]
            if masks is not None:
                masks = masks[-1:]
        analysis_text = data_dict.get("analysis", None)
        expression = data_dict["exp"]
        mask_dict = self.mask_dict[video]
        first_image_path = os.path.join(self.image_folder, rollout_images[0])
        (H, W) = get_hw(first_image_path)
        masks = []
        for frame in rollout_images:
            acc = np.zeros((H, W), dtype=np.uint8)
            for obj_id in mask_dict:
                obj_masks = mask_dict[obj_id]
                frame_key = os.path.splitext(os.path.basename(frame))[0]
                rle = obj_masks.get(frame_key)
                if rle is None:
                    rle = obj_masks.get(frame)
                if rle is None:
                    try:
                        rle = obj_masks.get(int(frame_key))
                    except Exception:
                        pass
                if rle is None:
                    continue
                m = maskUtils.decode(rle)
                if m is None:
                    continue
                if m.ndim == 3:
                    m = m.sum(axis=2)
                acc |= (m > 0).astype(np.uint8)
            masks.append(acc)
        masks = torch.from_numpy(np.stack(masks, axis=0).astype(np.uint8))
        cur_mask = masks[0]
        current_has_obj = True if torch.sum(cur_mask) > 0 else False
        cur_idx = frame_to_idx[current_frame]
        cur_act = actions[current_action_idx]
        plan_cot = cur_act.get("cot", "null")
        plan_action = (
            random.choice(cur_act["action"])
            if isinstance(cur_act.get("action"), list)
            else str(cur_act.get("action", "none"))
        )
        cot_draw = random.random()
        if cot_draw < self.p_cot_null:
            plan_cot = "null"
        elif cot_draw < self.p_cot_null + self.p_cot_invalid:
            plan_cot = "invalid"
        question = self.question_template.format(
            history=history_text,
            analysis=analysis_text,
            expression=expression,
            c_frame=cur_idx,
            plan_cot=plan_cot,
            plan_action=plan_action,
        )
        answer_value = AnswerPositive if current_has_obj else AnswerNegative
        if not current_has_obj:
            masks = None
        conversations = [
            {"from": "human", "value": question},
            {"from": "gpt", "value": answer_value},
        ]
        ret = {
            "images": images,
            "rollout_images": rollout_images,
            "conversations": conversations,
            "masks": masks,
            "memory_images": memory_images,
            "done_labels": done_labels,
            "presence_label": presence_label,
            "action_text": memory_action_text,
            "current_action_text": plan_action,
            "memory_calibrate_at": memory_calibrate_at,
            "expression": expression,
        }
        return ret

    @property
    def modality_length(self):
        return [random.randint(1000, 2000) for _ in range(self.real_len())]

    def mock_prepare_data(self, index):
        if self.dataset_type in ["refsav"]:
            mock_data_dict = {}
            video_info = self.video_infos[self.videos[index]]
            video_path = os.path.join(self.image_folder, video_info["video_path"])
            anno_path = os.path.join(self.image_folder, video_info["anno_path"])
            (video_path, anno_path) = sam2_path_patch(video_path, anno_path)
            if not os.path.exists(video_path):
                return None
            if not os.path.exists(anno_path):
                return None
            mock_data_dict.update(
                {
                    "video_name": video_info["video_path"],
                    "has_images": True,
                    "num_frames": 5,
                    "num_objects": len(video_info["objects"]),
                    "status": "valid",
                    "type": "video",
                }
            )
            return mock_data_dict
        index = index % self.real_len()
        selected_video_objects = self.video_infos[self.videos[index]]
        video_objects_infos = [
            copy.deepcopy(self.text_data[idx]) for idx in selected_video_objects
        ]
        if len(video_objects_infos) > self.select_number:
            selected_indexes = np.random.choice(
                len(video_objects_infos), self.select_number
            )
            video_objects_infos = [
                video_objects_infos[_idx] for _idx in selected_indexes
            ]
        else:
            selected_indexes = np.random.choice(
                len(video_objects_infos), self.select_number, replace=True
            )
            video_objects_infos = [
                video_objects_infos[_idx] for _idx in selected_indexes
            ]
        mock_data_dict = {}
        len_frames = len(video_objects_infos[0]["frames"])
        if len_frames > self.sampled_frames + 1:
            selected_frame_indexes = np.random.choice(
                len_frames, self.sampled_frames, replace=False
            )
        else:
            selected_frame_indexes = np.random.choice(
                len_frames, self.sampled_frames, replace=True
            )
        selected_frame_indexes.sort()
        for selected_frame_index in selected_frame_indexes:
            frame_id = video_objects_infos[0]["frames"][selected_frame_index]
            image_path = os.path.join(
                video_objects_infos[0]["video"], frame_id + ".jpg"
            )
            full_image_path = os.path.join(self.image_folder, image_path)
            if not self._check_image_exists(full_image_path):
                print(f"Image does not exist: {full_image_path}", flush=True)
                return None
        mock_data_dict.update(
            {
                "video_name": video_objects_infos[0]["video"],
                "has_images": True,
                "num_frames": len(selected_frame_indexes),
                "num_objects": len(video_objects_infos),
                "num_conversations": len(video_objects_infos) * 2,
                "status": "valid",
                "type": "video",
            }
        )
        return mock_data_dict
