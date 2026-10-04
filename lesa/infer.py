import argparse

from .engine import (
    add_inference_args, frame_paths, inference_config, load_model, run_item, save_run, set_seed,
)


def parse_args():
    parser = argparse.ArgumentParser(description='Run LESA on a video frame directory.')
    add_inference_args(parser)
    parser.add_argument('--frames', required=True)
    parser.add_argument('--expression', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--video-id', default='video')
    parser.add_argument('--exp-id', default='1')
    return parser.parse_args()


def main():
    args = parse_args()
    set_seed(0)
    config = inference_config(args)
    paths = frame_paths(args.frames)
    model, tokenizer = load_model(config)
    actions = run_item(
        model,
        tokenizer,
        config,
        paths,
        args.expression,
        args.output,
        args.video_id,
        args.exp_id,
    )
    save_run(
        args.output,
        config,
        [args.video_id],
        {args.video_id: {args.exp_id: actions}},
        frames=str(args.frames),
        expression=args.expression,
        videos=1,
        expressions=1,
    )
    print(f'Processed {len(paths)} frames. Output: {args.output}')


if __name__ == '__main__':
    main()
