import os
from typing import Literal
import pickle
import torch
import numpy as np
import copy
import random
import pycocotools.mask as maskUtils
from lesa.data import load_annotations
from .base import Sa2VABaseDataset
from .utils import sam2_path_patch, get_video_frames, decode_masklet, opencvimg_to_pil
from lesa.runtime.prompts import ANALYSIS_PROMPT

QuestionTemplate = ANALYSIS_PROMPT
AnswerTemplate = "\nNow ANALYZE the user's request according to common sense. \n\n<analysis>\n{cot}\n</analysis>\n\n"


class AnalysisDataset(Sa2VABaseDataset):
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
        select_number=None,
        sampled_frames=None,
        repeats=1,
        question_template=None,
        dataset_type: Literal["default", "refytvos", "refsav"] = "default",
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
        self.dataset_type = dataset_type
        self.select_number = select_number
        self.sampled_frames = sampled_frames
        self.question_template = question_template or QuestionTemplate
        assert annotation_file and tokenizer
        assert "train" in list_file
        (vid2metaid, metas) = self.json_file_preprocess(
            annotation_file, mask_file, list_file
        )
        self.video_infos = vid2metaid
        self.videos = list(self.video_infos.keys())
        self.text_data = metas
        self.repeats = repeats

    def real_len(self):
        return len(self.text_data)

    def __len__(self):
        return int(len(self.text_data) * self.repeats)

    def json_file_preprocess(self, annotation_file, mask_file, list_file):
        expression_datas, action_datas = load_annotations(annotation_file)
        with open(str(list_file), "r") as f:
            subset_videos = [line.strip() for line in f if line.strip()]
        train_expression_datas = {
            k: v for (k, v) in expression_datas.items() if k in subset_videos
        }
        metas = []
        anno_count = 0
        vid2metaid = {}
        for vid_name in train_expression_datas:
            vid_express_data = train_expression_datas[vid_name]
            vid_frames = sorted(vid_express_data["frames"])
            vid_len = len(vid_frames)
            exp_id_list = sorted(list(vid_express_data["expressions"].keys()))
            for exp_id in exp_id_list:
                analysis = action_datas[vid_name][exp_id]["analysis"]
                exp_dict = vid_express_data["expressions"][exp_id]
                meta = {}
                meta["video"] = vid_name
                meta["exp"] = exp_dict["exp"]
                anno_count += 1
                meta["exp_id"] = exp_id
                meta["analysis"] = analysis
                metas.append(meta)
                if vid_name not in vid2metaid.keys():
                    vid2metaid[vid_name] = []
                vid2metaid[vid_name].append(len(metas) - 1)
        return (vid2metaid, metas)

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
        if "masks" in data_dict:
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
                num_frames = len(images)
                image_token_str = self._create_token_string(
                    image_data["num_image_tokens"], num_frames
                )
                conversations = self._process_conversations_for_encoding(
                    data_dict["conversations"], image_token_str, is_video=True
                )
                if self.arch_type == "qwen" and "num_frame_tokens" in image_data:
                    conversations = self._expand_video_tokens(
                        conversations,
                        image_data["num_frame_tokens"],
                        image_data["num_image_tokens"],
                    )
                token_dict = self.get_inputid_labels(conversations)
                out_data_dict.update(token_dict)
                out_data_dict["memory_pixel_values"] = None
                out_data_dict["done_labels"] = None
                out_data_dict["presence_label"] = None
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
                1, 3, self.image_size, self.image_size
            )
            out_data_dict["masks"] = None
            out_data_dict["memory_pixel_values"] = None
            out_data_dict["done_labels"] = None
            out_data_dict["presence_label"] = None
        out_data_dict["type"] = "analysis"
        return out_data_dict

    def dataset_map_fn(self, data_dict, select_k=5):
        images = None
        masks = None
        exp = data_dict["exp"]
        analysis = data_dict["analysis"]
        conversations = []
        question = self.question_template.format(exp=exp)
        conversations.append({"from": "human", "value": question})
        answer = AnswerTemplate.format(cot=analysis)
        conversations.append({"from": "gpt", "value": answer})
        ret = {"images": images, "conversations": conversations, "masks": masks}
        return ret

    @property
    def modality_length(self):
        return [random.randint(100, 200) for _ in range(self.real_len())]

    def mock_prepare_data(self, index):
        if self.dataset_type in ["refsav"]:
            mock_data_dict = {}
            video_info = self.video_infos[self.videos[index]]
            video_path = os.path.join(self.image_folder, video_info["video_path"])
            anno_path = os.path.join(self.image_folder, video_info["anno_path"])
            (video_path, anno_path) = sam2_path_patch(video_path, anno_path)
            if not os.path.exists(video_path):
                print(f"Video path does not exist: {video_path}", flush=True)
                return None
            if not os.path.exists(anno_path):
                print(f"Annotation path does not exist: {anno_path}", flush=True)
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
