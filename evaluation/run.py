import argparse
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory


def command(script, *args, env=None):
    launcher = ['conda', 'run', '--no-capture-output', '-n', env, 'python'] if env else [sys.executable]
    subprocess.run(
        [*launcher, "-m", f"evaluation.{Path(script).stem}", *map(str, args)],
        check=True,
    )


def prepare_inputs(output, root, temporary):
    predictions = json.loads((output / 'actions.json').read_text())['videos']
    videos = (output / 'videos.txt').read_text().split()
    annotations = json.loads((root / 'annotations.json').read_text())['videos']
    selected = {
        video: {
            **annotations[video],
            'expressions': {
                exp: annotations[video]['expressions'][exp] for exp in predictions[video]
            },
        }
        for video in videos
    }
    (temporary / 'annotations.json').write_text(json.dumps({'videos': selected}))


def run_planning(config, output, temporary, metrics):
    command(
        'evaluate_mllm_score.py',
        '--gt_file',
        temporary / 'annotations.json',
        '--pred_file',
        output / 'actions.json',
        '--list_file',
        output / 'videos.txt',
        '--model_path',
        config['judge_weights'],
        '--output_log',
        metrics / 'planning_acc_no_fallback.json',
        '--num_gpus',
        config['num_gpus'],
        '--window_frames',
        config['window_frames'],
    )
    command(
        'evaluate_qwen_sim_score.py',
        '--gt_file',
        temporary / 'annotations.json',
        '--pred_file',
        output / 'actions.json',
        '--list_file',
        output / 'videos.txt',
        '--model_path',
        config['embedding_weights'],
        '--output_log',
        metrics / 'planning_similarity.json',
        '--num_gpus',
        config['num_gpus'],
        env=config['similarity_env'],
    )


def run_segmentation(config, root, output, temporary, metrics):
    command(
        'calculate_jfg_video_macro.py',
        '--gt',
        root / 'masks.json',
        '--expressions',
        temporary / 'annotations.json',
        '--list-file',
        output / 'videos.txt',
        '--method',
        f'lesa={output / "masks"}',
        '--out',
        metrics / 'jfg.json',
        '--num-workers',
        config['num_workers'],
    )
    command(
        'calculate_JF_mp.py',
        '--gt',
        root / 'masks.json',
        '--results_dir',
        output / 'masks',
        '--list_file',
        output / 'videos.txt',
        '--out',
        metrics / 'jf.csv',
        '--num_workers',
        config['num_workers'],
    )


def parse_args():
    parser = argparse.ArgumentParser(description='Evaluate LESA predictions on RVAS.')
    parser.add_argument('--judge-weights', default='weights/Qwen2.5-7B-Instruct')
    parser.add_argument('--embedding-weights', default='weights/Qwen3-Embedding-8B')
    parser.add_argument('--similarity-env', default='lesa-similarity')
    parser.add_argument('--window-frames', type=int, default=6)
    parser.add_argument('--num-gpus', type=int, default=1)
    parser.add_argument('--num-workers', type=int, default=8)
    parser.add_argument('--data-root', required=True)
    parser.add_argument('--output', required=True, help='Completed inference directory')
    parser.add_argument('--metrics-output', help='Defaults to a sibling <output>-metrics directory')
    parser.add_argument('--stage', choices=['planning', 'segmentation', 'all'], default='all')
    return parser.parse_args()


def main():
    args = parse_args()
    config = vars(args)
    root = Path(args.data_root)
    output = Path(args.output)
    metrics = (
        Path(args.metrics_output)
        if args.metrics_output
        else output.with_name(output.name + '-metrics')
    )
    metrics.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory() as directory:
        temporary = Path(directory)
        prepare_inputs(output, root, temporary)
        if args.stage in {'planning', 'all'}:
            run_planning(config, output, temporary, metrics)
        if args.stage in {'segmentation', 'all'}:
            run_segmentation(config, root, output, temporary, metrics)


if __name__ == '__main__':
    main()
