from functools import partial
from typing import Literal, Optional, Dict, List, Any
import torch
import numpy as np
import torchvision.transforms as T
from torchvision.transforms.functional import InterpolationMode
from PIL import Image
from torch.utils.data import Dataset
from mmengine import print_log
from xtuner.registry import BUILDER
from .utils import dynamic_preprocess, template_map_fn, tokenize_conversation


class Sa2VADatasetMixin:
    DEFAULT_IMG_CONTEXT_TOKEN = "<IMG_CONTEXT>"
    DEFAULT_IMG_START_TOKEN = "<img>"
    DEFAULT_IMG_END_TOKEN = "</img>"
    IMAGENET_MEAN = (0.485, 0.456, 0.406)
    IMAGENET_STD = (0.229, 0.224, 0.225)

    def _init_architecture_config(
        self, arch_type: Literal["intern_vl", "qwen", "llava"] = "intern_vl"
    ):
        self.arch_type = arch_type
        self.IMG_CONTEXT_TOKEN = self.DEFAULT_IMG_CONTEXT_TOKEN
        self.IMG_START_TOKEN = self.DEFAULT_IMG_START_TOKEN
        self.IMG_END_TOKEN = self.DEFAULT_IMG_END_TOKEN
        if self.arch_type == "qwen":
            self.IMG_CONTEXT_TOKEN = "<|image_pad|>"
            self.IMG_START_TOKEN = "<|vision_start|>"
            self.IMG_END_TOKEN = "<|vision_end|>"
        elif self.arch_type == "llava":
            self.IMG_CONTEXT_TOKEN = "<image>"
            self.IMG_START_TOKEN = ""
            self.IMG_END_TOKEN = ""

    def _init_image_processing_config(
        self,
        min_dynamic_patch: int = 1,
        max_dynamic_patch: int = 12,
        image_size: int = 448,
        use_thumbnail: bool = True,
        downsample_ratio: float = 0.5,
        patch_size: int = 14,
    ):
        self.min_dynamic_patch = min_dynamic_patch
        self.max_dynamic_patch = max_dynamic_patch
        self.use_thumbnail = use_thumbnail
        if self.arch_type == "llava":
            self.downsample_ratio = 1
            self.image_size = 336
        else:
            self.downsample_ratio = downsample_ratio
            self.image_size = image_size
        if self.arch_type == "qwen":
            self.patch_token = 1
            self.min_pixels_single = 512 * 28 * 28
            self.max_pixels_single = 2048 * 28 * 28
            self.min_pixels_multi = 128 * 28 * 28
            self.max_pixels_multi = 512 * 28 * 28
        else:
            self.patch_token = int(
                (self.image_size // patch_size) ** 2 * self.downsample_ratio**2
            )

    def _init_tokenizer(
        self, tokenizer_config, special_tokens: Optional[List[str]] = None
    ):
        self.tokenizer = BUILDER.build(tokenizer_config)
        if special_tokens is not None:
            self.tokenizer.add_tokens(special_tokens, special_tokens=True)

    def _init_image_processor(self, preprocessor_config=None):
        if preprocessor_config is None:
            self.transformer = T.Compose(
                [
                    T.Lambda(
                        lambda img: img.convert("RGB") if img.mode != "RGB" else img
                    ),
                    T.Resize(
                        (self.image_size, self.image_size),
                        interpolation=InterpolationMode.BICUBIC,
                    ),
                    T.ToTensor(),
                    T.Normalize(mean=self.IMAGENET_MEAN, std=self.IMAGENET_STD),
                ]
            )
            self.preprocessor = None
        else:
            self.transformer = None
            self.preprocessor = BUILDER.build(preprocessor_config)

    def _init_extra_image_processor(self, extra_image_processor_config=None):
        if extra_image_processor_config is not None:
            self.extra_image_processor = BUILDER.build(extra_image_processor_config)
        else:
            self.extra_image_processor = None

    def _setup_system_prompt(self):
        self._system = ""

    def _process_single_image(
        self, image: Image.Image, single_image_mode: bool = False
    ) -> Dict[str, Any]:
        result = {}
        if (
            hasattr(self, "extra_image_processor")
            and self.extra_image_processor is not None
        ):
            g_image = np.array(image)
            g_image = self.extra_image_processor.apply_image(g_image)
            g_pixel_values = torch.from_numpy(g_image).permute(2, 0, 1).contiguous()
            result["g_pixel_values"] = g_pixel_values
        if self.preprocessor is not None:
            if self.arch_type == "qwen":
                images = [image]
                merge_length = self.preprocessor.image_processor.merge_size**2
                _data_dict = self.preprocessor.image_processor(
                    images=images,
                    min_pixels=self.min_pixels_single,
                    max_pixels=self.max_pixels_single,
                )
                num_image_tokens = (
                    int(_data_dict["image_grid_thw"][0].prod()) // merge_length
                )
            elif self.arch_type == "llava":
                raise NotImplementedError(
                    "LLaVA preprocessor not implemented for single image mode"
                )
                _data_dict = self.preprocessor(
                    images, do_resize=True, size=(self.image_size, self.image_size)
                )
                _data_dict["pixel_values"] = np.stack(
                    _data_dict["pixel_values"], axis=0
                )
                _data_dict["pixel_values"] = torch.tensor(
                    _data_dict["pixel_values"], dtype=torch.float
                )
                num_image_tokens = (
                    _data_dict["pixel_values"].shape[0] * self.patch_token
                )
            else:
                raise NotImplementedError(
                    f"Preprocessor not implemented for {self.arch_type}"
                )
            result.update(_data_dict)
        else:
            assert self.transformer is not None, (
                "Transformer must be defined if no preprocessor"
            )
            if single_image_mode:
                images = [image]
            else:
                images = dynamic_preprocess(
                    image,
                    self.min_dynamic_patch,
                    self.max_dynamic_patch,
                    self.image_size,
                    self.use_thumbnail,
                )
            pixel_values = [self.transformer(img) for img in images]
            pixel_values = torch.stack(pixel_values)
            result["pixel_values"] = pixel_values
            num_image_tokens = pixel_values.shape[0] * self.patch_token
        result["num_image_tokens"] = num_image_tokens
        return result

    def _process_multiple_images(self, images: List[Image.Image]) -> Dict[str, Any]:
        result = {}
        pixel_values = []
        extra_pixel_values = []
        for image in images:
            image = image.convert("RGB")
            (ori_width, ori_height) = image.size
            if (
                hasattr(self, "extra_image_processor")
                and self.extra_image_processor is not None
            ):
                g_image = np.array(image)
                g_image = self.extra_image_processor.apply_image(g_image)
                g_pixel_values = torch.from_numpy(g_image).permute(2, 0, 1).contiguous()
                extra_pixel_values.append(g_pixel_values)
            if self.preprocessor is not None:
                pixel_values.append(image)
            else:
                transformed = self.transformer(image)
                pixel_values.append(transformed)
        if self.preprocessor is not None:
            if self.arch_type == "qwen":
                merge_length = self.preprocessor.image_processor.merge_size**2
                _data_dict = self.preprocessor.image_processor(
                    images=images,
                    min_pixels=self.min_pixels_multi,
                    max_pixels=self.max_pixels_multi,
                )
                num_frame_tokens = int(
                    _data_dict["image_grid_thw"][0].prod() // merge_length
                )
                num_frames = _data_dict["image_grid_thw"].shape[0]
                num_total_tokens = num_frame_tokens * num_frames
                result.update(_data_dict)
                result["num_frame_tokens"] = num_frame_tokens
                result["num_frames"] = num_frames
            elif self.arch_type == "llava":
                raise NotImplementedError(
                    "LLaVA preprocessor not implemented for multiple image mode"
                )
            else:
                raise NotImplementedError(
                    f"Preprocessor not implemented for {self.arch_type}"
                )
        else:
            pixel_values = torch.stack(pixel_values, dim=0)
            result["pixel_values"] = pixel_values
            num_total_tokens = len(images) * self.patch_token
        if extra_pixel_values:
            result["g_pixel_values"] = extra_pixel_values
        result["num_image_tokens"] = num_total_tokens
        return result

    def _create_token_string(self, num_tokens: int, num_frames: int = 1) -> str:
        if num_frames == 1:
            return f"{self.IMG_START_TOKEN}{self.IMG_CONTEXT_TOKEN * num_tokens}{self.IMG_END_TOKEN}"
        else:
            if (
                self.arch_type == "qwen"
                and hasattr(self, "patch_token")
                and (self.patch_token == 1)
            ):
                frame_token_str = f"{self.IMG_START_TOKEN}{self.IMG_CONTEXT_TOKEN}{self.IMG_END_TOKEN}"
            else:
                tokens_per_frame = num_tokens // num_frames
                frame_token_str = f"{self.IMG_START_TOKEN}{self.IMG_CONTEXT_TOKEN * tokens_per_frame}{self.IMG_END_TOKEN}"
            frame_tokens = [frame_token_str for _ in range(num_frames)]
            return frame_tokens

    def _create_image_token_string(self, num_image_tokens: int) -> str:
        return self._create_token_string(num_image_tokens, num_frames=1)

    def _process_conversations_for_encoding(
        self,
        conversations: List[Dict],
        image_token_str: Optional[str] = None,
        is_video: bool = False,
    ) -> List[Dict]:
        if (
            conversations
            and "input" in conversations[0]
            and ("output" in conversations[0])
        ):
            return conversations
        input_text = ""
        out_conversation = []
        while conversations and conversations[0]["from"] == "gpt":
            conversations = conversations[1:]
        conv_idx = 0
        for msg in conversations:
            if msg["from"] == "human":
                value = msg["value"]
                if "<image>" in value:
                    if image_token_str is None:
                        value = value.replace("<image>", "")
                    else:
                        num_image_placeholders = value.count("<image>")
                        if isinstance(image_token_str, list):
                            assert num_image_placeholders == len(image_token_str), (
                                f"Number of <image> tokens ({num_image_placeholders}) does not match number of image_token_str for video ({len(image_token_str)}), value={value}"
                            )
                            split_parts = value.split("<image>")
                            merged = []
                            for i in range(len(image_token_str)):
                                merged.append(split_parts[i])
                                merged.append(image_token_str[i])
                            merged.append(split_parts[-1])
                            value = "".join(merged)
                        else:
                            assert num_image_placeholders == 1, (
                                f"Number of <image> tokens ({num_image_placeholders}) does not match image_token_str for image, value={value}"
                            )
                            value = value.replace("<image>", image_token_str)
                        value = value.strip()
                input_text += value
            elif msg["from"] == "gpt":
                out_conversation.append(
                    {"input": input_text, "output": msg["value"].strip()}
                )
                input_text = ""
            else:
                raise NotImplementedError(f"Unknown message role: {msg['from']}")
            conv_idx += 1
        return out_conversation

    def get_inputid_labels(self, conversations: List[Dict]) -> Dict[str, List]:
        data_dict = {"conversation": conversations}
        result = self.template_map_fn(data_dict)
        data_dict.update(result)
        result = tokenize_conversation(
            data_dict, tokenizer=self.tokenizer, max_length=self.max_length
        )
        return result

    def _expand_video_tokens(
        self, conversations: List[Dict], num_frame_tokens: int, num_total_tokens: int
    ) -> List[Dict]:
        if (
            conversations
            and self.arch_type == "qwen"
            and hasattr(self, "patch_token")
            and (self.patch_token == 1)
        ):
            input_str = conversations[0]["input"]
            input_str = input_str.replace(
                self.IMG_CONTEXT_TOKEN, self.IMG_CONTEXT_TOKEN * num_frame_tokens
            )
            assert input_str.count(self.IMG_CONTEXT_TOKEN) == num_total_tokens, (
                f"Token count mismatch: expected {num_total_tokens}, got {input_str.count(self.IMG_CONTEXT_TOKEN)}"
            )
            conversations[0]["input"] = input_str
        return conversations

    def _get_modality_length_default(self, length: int = 100) -> int:
        return length

    def _read_image(self, image_path: str) -> Optional[Image.Image]:
        try:
            image = Image.open(image_path).convert("RGB")
            return image
        except Exception as e:
            print(f"Error reading image {image_path}: {e}", flush=True)
            print_log(f"Error reading image {image_path}: {e}", logger="current")
            return None

    def _check_image_exists(self, image_path: str) -> bool:
        try:
            with Image.open(image_path) as img:
                img.verify()
            return True
        except Exception:
            return False


class Sa2VABaseDataset(Dataset, Sa2VADatasetMixin):
    def __init__(
        self,
        tokenizer,
        prompt_template,
        max_length: int = 2048,
        special_tokens: Optional[List[str]] = None,
        arch_type: Literal["intern_vl", "qwen", "llava"] = "intern_vl",
        preprocessor=None,
        extra_image_processor=None,
        min_dynamic_patch: int = 1,
        max_dynamic_patch: int = 12,
        image_size: int = 448,
        use_thumbnail: bool = True,
        downsample_ratio: float = 0.5,
        patch_size: int = 14,
        max_refetch: int = 1000,
        repeats: float = 1.0,
        name: str = "Sa2VABaseDataset",
    ):
        super().__init__()
        self.template = prompt_template
        self.max_length = max_length
        self._max_refetch = max_refetch
        self.repeats = repeats
        self._index_mapping = None
        self.template_map_fn = partial(template_map_fn, template=self.template)
        self.name = name
        self._init_architecture_config(arch_type)
        self._init_image_processing_config(
            min_dynamic_patch,
            max_dynamic_patch,
            image_size,
            use_thumbnail,
            downsample_ratio,
            patch_size,
        )
        self._init_tokenizer(tokenizer, special_tokens)
        self._init_image_processor(preprocessor)
        self._init_extra_image_processor(extra_image_processor)
        self._setup_system_prompt()

    def __len__(self):
        return int(self.real_len() * self.repeats)

    def real_len(self):
        raise NotImplementedError("Subclasses must implement real_len")

    def _get_index_mapping(self):
        if self._index_mapping is None:
            real_length = self.real_len()
            total_length = len(self)
            if real_length <= 0:
                raise ValueError("Cannot build an index mapping for an empty dataset.")
            if total_length <= 0:
                self._index_mapping = np.empty(0, dtype=np.int64)
                return self._index_mapping
            if total_length == real_length:
                indices = np.arange(real_length, dtype=np.int64)
            elif self.repeats >= 1.0:
                indices = np.arange(total_length, dtype=np.int64) % real_length
            else:
                indices = np.floor(
                    np.arange(total_length, dtype=np.float64)
                    * real_length
                    / total_length
                ).astype(np.int64)
            self._index_mapping = indices
        return self._index_mapping

    def shuffle_indices(self):
        return self._get_index_mapping()

    def __getitem__(self, index):
        index_mapping = self._get_index_mapping()
        mapped_index = index_mapping[index]
        for _ in range(self._max_refetch + 1):
            data = self.prepare_data(mapped_index)
            if data is None:
                print("A Broken data for some reason ... ")
                mapped_index = self._rand_another_index()
                continue
            return data
        raise RuntimeError(
            f"Failed to get valid data after {self._max_refetch + 1} attempts"
        )

    def _rand_another_index(self) -> int:
        return np.random.randint(0, self.real_len())

    def prepare_data(self, index):
        raise NotImplementedError("Subclasses must implement prepare_data")

    @property
    def modality_length(self):
        return [self._get_modality_length_default() for _ in range(len(self))]
