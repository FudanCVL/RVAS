import argparse
import json
import os
from pathlib import Path

from .engine import add_inference_args, inference_config, load_model, run_item, save_run, set_seed


def parse_args():
    parser = argparse.ArgumentParser(description='Run LESA on RVAS videos and expressions.')
    add_inference_args(parser)
    parser.add_argument('--data-root', required=True)
    parser.add_argument('--split', choices=['train', 'val'], default='val')
    parser.add_argument('--output', required=True)
    return parser.parse_args()


def main():
    args = parse_args()
    import torch
    import torch.distributed as dist

    set_seed(0)
    rank = int(os.environ.get('RANK', 0))
    world_size = int(os.environ.get('WORLD_SIZE', 1))
    torch.cuda.set_device(int(os.environ.get('LOCAL_RANK', 0)))
    if world_size > 1:
        dist.init_process_group(backend='gloo')

    root = Path(args.data_root)
    output = Path(args.output)
    videos = (root / f'{args.split}.txt').read_text().split()
    expressions = json.loads((root / 'annotations.json').read_text())['videos']
    items = [
        (video_id, exp_id)
        for video_id in videos
        for exp_id in sorted(expressions[video_id]['expressions'])
    ]
    config = inference_config(args)
    model, tokenizer = load_model(config)
    actions = {}
    for video_id, exp_id in items[rank::world_size]:
        entry = expressions[video_id]
        paths = [
            root / 'JPEGImages' / video_id / f'{frame:05d}.jpg'
            for frame in range(entry['frame_count'])
        ]
        actions.setdefault(video_id, {})[exp_id] = run_item(
            model,
            tokenizer,
            config,
            paths,
            entry['expressions'][exp_id]['expression'],
            output,
            video_id,
            exp_id,
        )
        print(f'rank={rank} complete {video_id}/{exp_id}', flush=True)

    if world_size > 1:
        gathered = [None] * world_size if rank == 0 else None
        dist.gather_object(actions, gathered, dst=0)
        if rank == 0:
            actions = {}
            for shard in gathered:
                for video_id, entries in shard.items():
                    actions.setdefault(video_id, {}).update(entries)
        dist.destroy_process_group()
    if rank == 0:
        actions = {
            video: {exp: actions[video][exp] for exp in sorted(actions[video])} for video in videos
        }
        save_run(
            output,
            config,
            videos,
            actions,
            split=args.split,
            data_root=str(root),
            world_size=world_size,
            videos=len(videos),
            expressions=len(items),
        )


if __name__ == '__main__':
    main()
