data_root = "{{$LESA_DATA_ROOT:data/RVAS}}"
pretrained_root = "{{$LESA_PRETRAINED_ROOT:pretrained}}"
path = pretrained_root + "/Sa2VA-8B"
pretrained_pth = pretrained_root + "/Sa2VA-8B.pth"
max_iters = 80000
accumulative_counts = 4
special_tokens = [
    "[SEG]",
    "<p>",
    "</p>",
    "<vp>",
    "</vp>",
    "[MEM]",
    "<TASK_PLAN>",
    "<TASK_SEG>",
]
template = "qwen_chat"
prompt_template = dict(
    SYSTEM="<|im_start|>system\n{system}<|im_end|>\n",
    INSTRUCTION="<|im_start|>user\n{input}<|im_end|>\n<|im_start|>assistant\n",
    SUFFIX="<|im_end|>",
    SUFFIX_AS_EOS=True,
    SEP="\n",
    STOP_WORDS=["<|im_end|>", "<|endoftext|>"],
)
tokenizer = dict(
    type="lesa.runtime.tokenization_internlm2.InternLM2Tokenizer.from_pretrained",
    pretrained_model_name_or_path=path,
    padding_side="right",
)

model = {
    "controller_only_training": False,
    "empty_gt_loss_weight": 1.0,
    "empty_rollout_loss_weight": 1.0,
    "frozen_sam2_decoder": False,
    "grounding_encoder": {
        "type": "lesa.training.sam2.SAM2TrainRunner",
    },
    "loss_dice": {
        "activate": True,
        "eps": 1.0,
        "loss_weight": 3.0,
        "naive_dice": True,
        "reduction": "mean",
        "type": "lesa.training.losses.DiceLoss",
        "use_sigmoid": True,
    },
    "loss_mask": {
        "loss_weight": 1.5,
        "reduction": "mean",
        "type": "lesa.training.losses.CrossEntropyLoss",
        "use_sigmoid": True,
    },
    "loss_sample_points": True,
    "mask_loss_last_frame_only": True,
    "mllm": {
        "freeze_llm": True,
        "freeze_visual_encoder": True,
        "llm_lora": {
            "bias": "none",
            "lora_alpha": 512,
            "lora_dropout": 0.05,
            "modules_to_save": None,
            "r": 256,
            "task_type": "CAUSAL_LM",
            "type": "peft.LoraConfig",
        },
        "model_path": path,
        "type": "lesa.training.internvl.InternVLMLLM",
    },
    "pretrained_pth": pretrained_pth,
    "special_tokens": special_tokens,
    "temporal_sam2_rollout": False,
    "tokenizer": tokenizer,
    "training_bs": 1,
    "trigger_auxiliary_loss_weight": 0.4,
    "trigger_primary_loss_weight": 0.0,
    "type": "lesa.training.model.LESATrainModel",
    "video_manager": {
        "hidden_dim": 512,
        "memory_limits": (6, 4, 4, 1),
        "memory_tokens_per_slot": 32,
        "process_all_training_frames": True,
        "type": "lesa.training.controller.LESATrainController",
    },
}

dataset_common = {
    "tokenizer": tokenizer,
    "special_tokens": special_tokens,
    "prompt_template": prompt_template,
    "max_length": 8192,
    "image_folder": data_root + "/JPEGImages",
    "annotation_file": data_root + "/annotations.json",
    "list_file": data_root + "/train.txt",
    "name": "FinetuneDataset",
}

trajectory_common = dict(
    **dataset_common,
    **{
        "calibration_gap_bins": ((1, 9, 0.25), (10, 25, 0.25), (26, 40, 0.5)),
        "calibration_probability": 0.7,
        "calibration_warmup_range": (32, 48),
        "downsample_ratio": 0.5,
        "extra_image_processor": {
            "target_length": 1024,
            "type": "lesa.training.resize.DirectResize",
        },
        "memory_content_tokens": 480,
        "no_calibration_length_range": (48, 96),
        "no_calibration_long_fraction": 0.5,
        "sampling_seed": 42,
        "mask_file": data_root + "/masks.json",
    },
)

analysis_dataset = dict(
    **dataset_common, type="lesa.training.datasets.analysis.AnalysisDataset", repeats=3
)
planning_dataset = dict(
    **trajectory_common,
    type="lesa.training.datasets.targets.PlanningTrainDataset",
    repeats=1,
    sample_rest_num=4,
)
segmentation_dataset = dict(
    **trajectory_common,
    type="lesa.training.datasets.targets.SegmentationTrainDataset",
    repeats=1,
    empty_anchor_ratio=2.0,
    empty_sampling_strategy="uniform",
    min_empty_anchors=1,
    controller_only=False,
    seg_rollout_frames=1,
)
train_dataset = dict(
    type="lesa.training.datasets.utils.ConcatDatasetSa2VA",
    datasets=[analysis_dataset, planning_dataset, segmentation_dataset],
)
train_dataloader = dict(
    batch_size=1,
    num_workers=8,
    persistent_workers=True,
    dataset=train_dataset,
    collate_fn=dict(type="lesa.training.datasets.utils.sa2va_collect_fn"),
    sampler=dict(
        type="lesa.training.datasets.utils.SynchronizedTaskDistributedSampler",
        shuffle=True,
        drop_last=False,
        gradient_accumulation_steps=accumulative_counts,
    ),
)
train_cfg = dict(type="xtuner.engine.runner.TrainLoop", max_iters=max_iters)
param_scheduler = [
    dict(
        type="mmengine.optim.LinearLR",
        start_factor=1e-5,
        by_epoch=False,
        begin=0,
        end=6913,
    ),
    dict(
        type="mmengine.optim.CosineAnnealingLR",
        eta_min=0.0,
        by_epoch=False,
        begin=6913,
        end=138272,
    ),
]
optim_wrapper = {
    "optimizer": {
        "betas": (0.9, 0.999),
        "lr": 4e-05,
        "type": "torch.optim.AdamW",
        "weight_decay": 0.05,
    },
    "type": "DeepSpeedOptimWrapper",
}

strategy = {
    "config": {
        "bf16": {"enabled": True},
        "fp16": {"enabled": False, "initial_scale_power": 16},
        "gradient_accumulation_steps": "auto",
        "gradient_clipping": "auto",
        "train_micro_batch_size_per_gpu": "auto",
        "zero_allow_untested_optimizer": True,
        "zero_force_ds_cpu_optimizer": False,
        "zero_optimization": {"overlap_comm": True, "stage": 2},
    },
    "exclude_frozen_parameters": True,
    "gradient_accumulation_steps": 4,
    "gradient_clipping": 1,
    "sequence_parallel_size": 1,
    "train_micro_batch_size_per_gpu": 1,
    "type": "xtuner.engine.DeepSpeedStrategy",
}

default_hooks = {
    "checkpoint": {
        "by_epoch": False,
        "interval": 1000,
        "max_keep_ckpts": -1,
        "save_optimizer": True,
        "type": "mmengine.hooks.CheckpointHook",
    },
    "logger": {
        "interval": 10,
        "log_metric_by_epoch": False,
        "type": "mmengine.hooks.LoggerHook",
    },
    "param_scheduler": {"type": "mmengine.hooks.ParamSchedulerHook"},
    "sampler_seed": {"type": "mmengine.hooks.DistSamplerSeedHook"},
    "timer": {"type": "mmengine.hooks.IterTimerHook"},
}

env_cfg = {
    "cudnn_benchmark": True,
    "dist_cfg": {"backend": "nccl"},
    "mp_cfg": {"mp_start_method": "fork", "opencv_num_threads": 0},
}

randomness = {"deterministic": False, "seed": 42}

log_processor = {"by_epoch": False}

runner_type = "FlexibleRunner"
load_from = None
resume = False
work_dir = "work_dirs/lesa"
log_level = "INFO"
visualizer = None
custom_hooks = []
