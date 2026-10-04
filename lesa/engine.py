import json
import random
from pathlib import Path


def set_seed(seed):
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def add_inference_args(parser):
    group = parser.add_argument_group('model and inference')
    group.add_argument('--weights', default='weights')
    group.add_argument('--max-new-tokens', type=int, default=768)
    group.add_argument('--trigger-threshold', type=float, default=0.4)
    group.add_argument('--presence-on-threshold', type=float, default=0.5)
    group.add_argument('--presence-off-threshold', type=float, default=0.4)
    group.add_argument('--min-trigger-interval', type=int, default=3)
    group.add_argument('--lookback-frames', type=int, default=8)


def inference_config(args):
    return {
        'release': 'lesa',
        'weights': args.weights,
        'max_new_tokens': args.max_new_tokens,
        'runtime': {
            'trigger_threshold': args.trigger_threshold,
            'presence_on_threshold': args.presence_on_threshold,
            'presence_off_threshold': args.presence_off_threshold,
            'min_trigger_interval': args.min_trigger_interval,
            'lookback_frames': args.lookback_frames,
        },
    }


def load_model(config):
    import torch

    from .runtime.configuration_sa2va_chat import Sa2VAChatConfig
    from .runtime.modeling_lesa_chat import LESAChatModel
    from .runtime.tokenization_internlm2 import InternLM2Tokenizer

    weights = config['weights']
    model_config = Sa2VAChatConfig.from_pretrained(weights)
    for key, value in config['runtime'].items():
        setattr(model_config, key, value)

    model, loading_info = LESAChatModel.from_pretrained(
        weights,
        config=model_config,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        use_flash_attn=True,
        output_loading_info=True,
    )
    errors = {
        key: loading_info[key]
        for key in ('missing_keys', 'unexpected_keys', 'mismatched_keys', 'error_msgs')
        if loading_info.get(key)
    }
    if errors:
        raise RuntimeError(f'Checkpoint does not match the release runtime: {errors}')

    tokenizer = InternLM2Tokenizer.from_pretrained(weights)
    return model.eval().cuda(), tokenizer


def frame_paths(folder):
    paths = sorted(
        path for path in Path(folder).iterdir() if path.suffix.lower() in {'.jpg', '.jpeg', '.png'}
    )
    if not paths:
        raise ValueError(f'No frames in {folder}')
    return paths


def run_item(model, tokenizer, config, paths, expression, output, video_id, exp_id):
    import numpy as np
    import torch
    from PIL import Image

    paths = list(paths)
    mask_dir = Path(output) / 'masks' / video_id / str(exp_id)
    mask_dir.mkdir(parents=True, exist_ok=False)
    frames = [Image.open(path).convert('RGB') for path in paths]
    with torch.inference_mode():
        result = model.predict_forward_rvas(
            video=frames,
            expression=expression,
            tokenizer=tokenizer,
            max_new_tokens=config['max_new_tokens'],
        )

    for frame_index, path in enumerate(paths):
        mask = result['mask_sequence'].get(frame_index)
        if mask is None:
            mask = np.zeros((frames[frame_index].height, frames[frame_index].width), dtype=bool)
        image = Image.fromarray(np.asarray(mask, dtype=np.uint8) * 255)
        image.save(mask_dir / f'{path.stem}.png')

    return {
        'actions': [
            {'frame': paths[int(frame)].stem, 'action': [action]}
            for frame, action in sorted(result['results'].items(), key=lambda item: int(item[0]))
        ]
    }


def save_run(output, config, video_ids, actions, **metadata):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    (output / 'actions.json').write_text(
        json.dumps({'videos': actions}, ensure_ascii=False, indent=2) + '\n'
    )
    (output / 'videos.txt').write_text('\n'.join(video_ids) + '\n')
    (output / 'run.json').write_text(
        json.dumps({**config, **metadata, 'seed': 0}, ensure_ascii=False, indent=2) + '\n'
    )
