import copy
import math
from PIL import Image
import cv2
import numpy as np
import torch
from typing import Dict, List, Sequence
from torch.nn.utils.rnn import pad_sequence
from xtuner.dataset.utils import get_bos_eos_token_ids
from xtuner.utils import IGNORE_INDEX, DEFAULT_PAD_TOKEN_INDEX
from xtuner.registry import BUILDER
from mmengine.logging import print_log
import pycocotools.mask as maskUtils
from torch.utils.data import ConcatDataset as TorchConcatDataset
from torch.utils.data import Sampler
import torch.distributed as dist


def find_closest_aspect_ratio(aspect_ratio, target_ratios, width, height, image_size):
    best_ratio_diff = float("inf")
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


def dynamic_preprocess(
    image, min_num=1, max_num=6, image_size=448, use_thumbnail=False
):
    (orig_width, orig_height) = image.size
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
            i % (target_width // image_size) * image_size,
            i // (target_width // image_size) * image_size,
            (i % (target_width // image_size) + 1) * image_size,
            (i // (target_width // image_size) + 1) * image_size,
        )
        split_img = resized_img.crop(box)
        processed_images.append(split_img)
    assert len(processed_images) == blocks
    if use_thumbnail and len(processed_images) != 1:
        thumbnail_img = image.resize((image_size, image_size))
        processed_images.append(thumbnail_img)
    return processed_images


def tokenize_conversation(example, tokenizer, max_length):
    (bos_token_id, eos_token_id) = get_bos_eos_token_ids(tokenizer)
    (input_ids, labels) = ([], [])
    next_needs_bos_token = True
    for single_turn_conversation in example["conversation"]:
        input = single_turn_conversation["input"]
        input_encode = tokenizer.encode(input, add_special_tokens=False)
        if next_needs_bos_token:
            input_ids += bos_token_id
            labels += [IGNORE_INDEX] * len(bos_token_id)
        input_ids += input_encode
        labels += [IGNORE_INDEX] * len(input_encode)
        output_with_loss = single_turn_conversation.get("output_with_loss", True)
        output = single_turn_conversation["output"]
        output_encode = tokenizer.encode(output, add_special_tokens=False)
        input_ids += output_encode
        if output_with_loss:
            labels += copy.deepcopy(output_encode)
        else:
            labels += [IGNORE_INDEX] * len(output_encode)
        if single_turn_conversation.get("need_eos_token", True):
            next_needs_bos_token = True
            input_ids += eos_token_id
            if output_with_loss:
                labels += copy.deepcopy(eos_token_id)
            else:
                labels += [IGNORE_INDEX] * len(eos_token_id)
        else:
            next_needs_bos_token = False
        sep = single_turn_conversation.get("sep", "")
        if sep != "":
            sep_encode = tokenizer.encode(sep, add_special_tokens=False)
            input_ids += sep_encode
            labels += [IGNORE_INDEX] * len(sep_encode)
    if len(input_ids) > max_length:
        input_ids = input_ids[:max_length]
        labels = labels[:max_length]
    return {"input_ids": input_ids, "labels": labels}


def template_map_fn(example, template):
    conversation = example.get("conversation", [])
    for i, single_turn_conversation in enumerate(conversation):
        input = single_turn_conversation.get("input", "")
        if input is None:
            input = ""
        input_text = template.INSTRUCTION.format(input=input, round=i + 1)
        system = single_turn_conversation.get("system", "")
        if system != "" and system is not None:
            system = template.SYSTEM.format(system=system)
            input_text = system + input_text
        single_turn_conversation["input"] = input_text
        if template.get("SUFFIX", None):
            output_text = single_turn_conversation.get("output", "")
            output_text += template.SUFFIX
            single_turn_conversation["output"] = output_text
        single_turn_conversation["need_eos_token"] = not template.get(
            "SUFFIX_AS_EOS", False
        )
        single_turn_conversation["sep"] = template.get("SEP", "")
    return {"conversation": conversation}


def sa2va_collect_fn(
    instances: Sequence[Dict],
    pad_index: int = DEFAULT_PAD_TOKEN_INDEX,
    return_hf_format: bool = False,
    use_varlen_attn: bool = False,
):
    assert not return_hf_format, "return_hf_format is not supported yet."
    assert not use_varlen_attn, "use_varlen_attn is not supported yet."
    if len(instances) != 1:
        raise ValueError("Training requires per-device batch_size=1")
    (input_ids, labels) = ([], [])
    types = set()
    has_image = any((inst.get("pixel_values") is not None for inst in instances))
    has_pe = any((inst.get("image_grid_thw", None) is not None for inst in instances))
    has_grounding_image = any(
        (inst.get("g_pixel_values") is not None for inst in instances)
    )
    has_mask = any((inst.get("masks") is not None for inst in instances))
    has_memory_pixel_values = any(
        (inst.get("memory_pixel_values") is not None for inst in instances)
    )
    has_done_labels = any((inst.get("done_labels") is not None for inst in instances))
    has_presence_label = any(
        (inst.get("presence_label") is not None for inst in instances)
    )
    has_action_text = any((inst.get("action_text") is not None for inst in instances))
    has_current_action_text = any(
        (inst.get("current_action_text") is not None for inst in instances)
    )
    has_memory_calibrate_at = any(
        (inst.get("memory_calibrate_at") is not None for inst in instances)
    )
    has_controller_event_positions = any(
        (inst.get("controller_event_positions") is not None for inst in instances)
    )
    has_controller_event_actions = any(
        (inst.get("controller_event_actions") is not None for inst in instances)
    )
    has_dynamic_calibration = any(
        (inst.get("dynamic_calibration") is not None for inst in instances)
    )
    has_expression = any((inst.get("expression") is not None for inst in instances))
    has_vp = any((inst.get("vp_overall_mask") is not None for inst in instances))
    has_prompt_mask = any((inst.get("prompt_masks") is not None for inst in instances))
    assert has_vp and has_prompt_mask or (not has_vp and (not has_prompt_mask)), (
        f"Inconsistent presence of visual prompts and prompt masks {has_vp} {has_prompt_mask}"
    )
    pixel_values = []
    frames_per_batch = []
    image_grid_thw = []
    grounding_pixel_values = []
    object_masks = []
    vp_overall_mask = []
    prompt_masks = []
    memory_pixel_values = []
    done_labels = []
    presence_label = []
    action_text = []
    current_action_text = []
    memory_calibrate_at = []
    controller_event_positions = []
    controller_event_actions = []
    dynamic_calibration = []
    expression = []
    for example in instances:
        input_ids.append(torch.LongTensor(example["input_ids"]))
        labels.append(torch.LongTensor(example["labels"]))
        types.add(example["type"])
        if has_image:
            pixel_values.append(example["pixel_values"])
            if has_pe:
                image_grid_thw.append(example["image_grid_thw"])
            if has_vp:
                if (
                    "vp_overall_mask" in example.keys()
                    and example["vp_overall_mask"] is not None
                ):
                    vp_overall_mask.append(example["vp_overall_mask"])
                else:
                    vp_overall_mask.append(
                        torch.Tensor([False] * len(example["pixel_values"]))
                    )
        if has_grounding_image and "g_pixel_values" in example.keys():
            if isinstance(example["g_pixel_values"], list):
                grounding_pixel_values += example["g_pixel_values"]
                frames_per_batch.append(len(example["g_pixel_values"]))
            else:
                grounding_pixel_values.append(example["g_pixel_values"])
                frames_per_batch.append(1)
        if has_mask:
            if "masks" in example.keys() and example["masks"] is not None:
                if isinstance(example["masks"], list):
                    if isinstance(example["masks"][0], np.ndarray):
                        _masks = np.stack(example["masks"], axis=0)
                        _masks = torch.from_numpy(_masks)
                        object_masks.append(_masks)
                    else:
                        object_masks.append(torch.stack(example["masks"], dim=0))
                else:
                    object_masks.append(example["masks"])
        if has_prompt_mask:
            if "prompt_masks" in example.keys():
                prompt_masks.append(example["prompt_masks"])
        if has_memory_pixel_values:
            memory_pixel_values.append(example.get("memory_pixel_values"))
        if has_done_labels:
            done_labels.append(example.get("done_labels"))
        if has_presence_label:
            presence_label.append(example.get("presence_label"))
        if has_action_text:
            action_text.append(example.get("action_text"))
        if has_current_action_text:
            current_action_text.append(example.get("current_action_text"))
        if has_memory_calibrate_at:
            memory_calibrate_at.append(list(example.get("memory_calibrate_at") or []))
        if has_controller_event_positions:
            controller_event_positions.append(
                list(example.get("controller_event_positions") or [])
            )
        if has_controller_event_actions:
            controller_event_actions.append(
                list(example.get("controller_event_actions") or [])
            )
        if has_dynamic_calibration:
            dynamic_calibration.append(bool(example.get("dynamic_calibration")))
        if has_expression:
            expression.append(example.get("expression"))
    ori_length = [len(ids) for ids in input_ids]
    if len(instances) > 1:
        input_ids = pad_sequence(input_ids, batch_first=True, padding_value=pad_index)
        labels = pad_sequence(labels, batch_first=True, padding_value=IGNORE_INDEX)
    else:
        input_ids = torch.stack(input_ids)
        labels = torch.stack(labels)
    attention_mask = torch.zeros_like(input_ids).bool()
    for i, length in enumerate(ori_length):
        attention_mask[i, :length] = True
    (bs, seq_len) = input_ids.shape
    position_ids = torch.arange(seq_len).unsqueeze(0).long().repeat(bs, 1)
    data_dict = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "position_ids": position_ids,
        "labels": labels,
        "type": types,
    }
    if has_image:
        data_dict["frames_per_batch"] = frames_per_batch
        data_dict["pixel_values"] = pixel_values
        for pixel_values_per_sample in pixel_values:
            assert isinstance(pixel_values_per_sample, torch.Tensor)
        if has_pe:
            data_dict["image_grid_thw"] = image_grid_thw
    if has_vp:
        data_dict["vp_overall_mask"] = torch.cat(vp_overall_mask, dim=0)
    if has_prompt_mask:
        data_dict["prompt_masks"] = prompt_masks
    if has_grounding_image:
        data_dict["g_pixel_values"] = grounding_pixel_values
    if has_mask:
        data_dict["masks"] = object_masks
    if has_memory_pixel_values:
        template = next((m for m in memory_pixel_values if m is not None), None)
        if template is not None:
            memory_pixel_values = [
                torch.zeros_like(template) if m is None else m
                for m in memory_pixel_values
            ]
            data_dict["memory_pixel_values"] = torch.stack(memory_pixel_values, dim=0)
    if has_done_labels:
        template = next((m for m in done_labels if m is not None), None)
        if template is not None:
            done_labels = [
                torch.zeros_like(template) if m is None else m for m in done_labels
            ]
            data_dict["done_labels"] = torch.stack(done_labels, dim=0)
    if has_presence_label:
        template = next((m for m in presence_label if m is not None), None)
        if template is not None:
            presence_label = [
                torch.zeros_like(template) if m is None else m for m in presence_label
            ]
            data_dict["presence_label"] = torch.stack(presence_label, dim=0)
    if has_action_text:
        action_text = ["" if t is None else t for t in action_text]
        data_dict["action_text"] = action_text
    if has_current_action_text:
        current_action_text = ["" if t is None else t for t in current_action_text]
        data_dict["current_action_text"] = current_action_text
    if has_memory_calibrate_at:
        data_dict["memory_calibrate_at"] = memory_calibrate_at
    if has_controller_event_positions:
        data_dict["controller_event_positions"] = controller_event_positions
    if has_controller_event_actions:
        data_dict["controller_event_actions"] = controller_event_actions
    if has_dynamic_calibration:
        data_dict["dynamic_calibration"] = dynamic_calibration
    if has_expression:
        expression = ["" if t is None else t for t in expression]
        data_dict["expression"] = expression
    return {"data": data_dict, "data_samples": None}


def sam2_path_patch(video_path, anno_path):
    if "sav_train" in video_path:
        path_parts = video_path.split("/")
        sav_train_idx = None
        duplicate_idx = None
        for i, part in enumerate(path_parts):
            if part == "sav_train":
                assert sav_train_idx is None, "Multiple 'sav_train' directories found."
                sav_train_idx = i
        if sav_train_idx is not None:
            if path_parts[sav_train_idx - 1] == path_parts[sav_train_idx + 1]:
                duplicate_idx = sav_train_idx - 1
        if duplicate_idx is not None:
            del path_parts[duplicate_idx]
            video_path = "/".join(path_parts)
            anno_parts = anno_path.split("/")
            del anno_parts[duplicate_idx]
            anno_path = "/".join(anno_parts)
    return (video_path, anno_path)


def get_video_frames(video_path) -> List[np.ndarray]:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print("Error: Cannot open video file.")
        return []
    frames = []
    frame_id = 0
    while True:
        (ret, frame) = cap.read()
        if not ret:
            break
        frames.append(frame)
        frame_id += 1
    cap.release()
    return frames


def decode_masklet(masklet):
    masks = []
    for _rle in masklet:
        mask = maskUtils.decode(_rle)
        masks.append(mask)
    return masks


def get_hw(image_path):
    import PIL

    im = PIL.Image.open(image_path)
    return (im.size[1], im.size[0])


def generate_fid_idx_dict(frames_list):
    frame_to_idx = {str(f): i for (i, f) in enumerate(frames_list)}
    int_to_fid = {}
    for f in frames_list:
        fs = str(f)
        if fs.isdigit():
            int_to_fid[int(fs)] = fs
    return (frame_to_idx, int_to_fid)


def opencvimg_to_pil(image: np.ndarray) -> Image.Image:
    image = image[:, :, ::-1]
    return Image.fromarray(image).convert("RGB")


class ConcatDatasetSa2VA(TorchConcatDataset):
    def __init__(self, datasets: List[dict]):
        datasets_instance = []
        for cfg in datasets:
            datasets_instance.append(BUILDER.build(cfg))
        super().__init__(datasets=datasets_instance)
        print_log(f"Initialized ConcatDataset with {len(datasets)} datasets.")
        for dataset in self.datasets:
            print_log(f"{repr(dataset.name)}")
            print_log(f"------Number of samples: {len(dataset)}")
            print_log(f"------Real Length: {dataset.real_len()}")

    def __repr__(self):
        main_str = "Dataset as a concatenation of multiple datasets. \n"
        main_str += ",\n".join([f"{repr(dataset)}" for dataset in self.datasets])
        return main_str


class SynchronizedTaskDistributedSampler(Sampler):
    def __init__(
        self,
        dataset,
        num_replicas=None,
        rank=None,
        shuffle=True,
        seed=0,
        drop_last=False,
        gradient_accumulation_steps=1,
    ):
        if num_replicas is None:
            if not dist.is_available() or not dist.is_initialized():
                num_replicas = 1
            else:
                num_replicas = dist.get_world_size()
        if rank is None:
            if not dist.is_available() or not dist.is_initialized():
                rank = 0
            else:
                rank = dist.get_rank()
        self.dataset = dataset
        self.num_replicas = num_replicas
        self.rank = rank
        self.shuffle = shuffle
        self.seed = seed
        self.drop_last = drop_last
        self.gradient_accumulation_steps = int(gradient_accumulation_steps)
        self.epoch = 0
        self.child_lengths = [len(child) for child in dataset.datasets]
        self.child_buckets = []
        self.child_samples = []
        for child, child_len in zip(dataset.datasets, self.child_lengths):
            buckets = {}
            group_key_fn = getattr(child, "distributed_sync_group_key", None)
            for index in range(child_len):
                key = group_key_fn(index) if group_key_fn is not None else None
                buckets.setdefault(key, []).append(index)
            bucket_indices = list(buckets.values())
            self.child_buckets.append(bucket_indices)
            if drop_last:
                sample_count = sum(
                    (
                        len(bucket)
                        // num_replicas
                        // self.gradient_accumulation_steps
                        * self.gradient_accumulation_steps
                        for bucket in bucket_indices
                    )
                )
            else:
                sample_count = sum(
                    (
                        math.ceil(
                            len(bucket)
                            / num_replicas
                            / self.gradient_accumulation_steps
                        )
                        * self.gradient_accumulation_steps
                        for bucket in bucket_indices
                    )
                )
            self.child_samples.append(sample_count)
        self.num_samples = sum(self.child_samples)

    def __iter__(self):
        generator = torch.Generator()
        generator.manual_seed(self.seed + self.epoch)
        task_blocks = []
        offset = 0
        for child_len, bucket_indices in zip(self.child_lengths, self.child_buckets):
            for source_bucket in bucket_indices:
                if self.shuffle:
                    order = torch.randperm(
                        len(source_bucket), generator=generator
                    ).tolist()
                    indices = [source_bucket[i] for i in order]
                else:
                    indices = list(source_bucket)
                if self.drop_last:
                    target_size = (
                        len(indices)
                        // (self.num_replicas * self.gradient_accumulation_steps)
                        * self.num_replicas
                        * self.gradient_accumulation_steps
                    )
                    indices = indices[:target_size]
                else:
                    target_size = (
                        math.ceil(
                            len(indices)
                            / (self.num_replicas * self.gradient_accumulation_steps)
                        )
                        * self.num_replicas
                    )
                    target_size *= self.gradient_accumulation_steps
                    if target_size > len(indices):
                        missing = target_size - len(indices)
                        indices += [indices[i % len(indices)] for i in range(missing)]
                indices = [offset + index for index in indices]
                groups = [
                    indices[i : i + self.num_replicas]
                    for i in range(0, target_size, self.num_replicas)
                ]
                block_size = self.gradient_accumulation_steps
                task_blocks.extend(
                    (
                        groups[i : i + block_size]
                        for i in range(0, len(groups), block_size)
                    )
                )
            offset += child_len
        if self.shuffle:
            block_order = torch.randperm(len(task_blocks), generator=generator).tolist()
            task_blocks = [task_blocks[i] for i in block_order]
        task_groups = [group for block in task_blocks for group in block]
        rank_indices = [group[self.rank] for group in task_groups]
        return iter(rank_indices)

    def __len__(self):
        return self.num_samples

    def set_epoch(self, epoch):
        self.epoch = epoch
