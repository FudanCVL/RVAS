#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Evaluate action similarity by forward-filling actions and averaging frame scores per video."""

from lesa.data import load_annotations

import json
import argparse
import torch
import torch.nn.functional as F
from torch import Tensor
from transformers import AutoTokenizer, AutoModel
from typing import List, Dict
import os
from pathlib import Path
import torch.multiprocessing as mp
from tqdm import tqdm

TASK = 'Given several action phrases as queries, determine whether retrieved action correctly follow its semantics.'


def atomic_json_dump(data, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    with open(tmp_path, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_path, path)


def last_token_pool(last_hidden_states: Tensor, attention_mask: Tensor) -> Tensor:
    left_padding = attention_mask[:, -1].sum() == attention_mask.shape[0]
    if left_padding:
        return last_hidden_states[:, -1]
    else:
        sequence_lengths = attention_mask.sum(dim=1) - 1
        batch_size = last_hidden_states.shape[0]
        return last_hidden_states[
            torch.arange(batch_size, device=last_hidden_states.device), sequence_lengths
        ]


def get_detailed_instruct(task_description: str, query: str) -> str:
    return f'Instruct: {task_description}\nQuery:{query}'


def encode_texts(texts, tokenizer, model, batch_size):
    embeddings = {}
    texts = sorted(set(texts))
    for start in range(0, len(texts), batch_size):
        batch_texts = texts[start : start + batch_size]
        batch = tokenizer(
            batch_texts,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors='pt',
        ).to(model.device)
        with torch.inference_mode():
            outputs = model(**batch)
            vectors = last_token_pool(outputs.last_hidden_state, batch['attention_mask'])
            vectors = F.normalize(vectors.float(), p=2, dim=1).cpu()
        embeddings.update(zip(batch_texts, vectors))
    return embeddings


def is_new_action(value):
    return isinstance(value, str) and value.strip().rstrip('.').lower() not in {
        '',
        'continue',
        'none',
        'invalid',
    }


def find_active_action(action_map: Dict[int, any], sorted_keys: List[int], current_frame: int):
    last_action = None
    for k in sorted_keys:
        if k <= current_frame:
            last_action = action_map[k]
        else:
            break
    return last_action


def evaluate_actions_worker(
    rank: int,
    world_size: int,
    gt_data: dict,
    pred_data: dict,
    exp_data: dict,
    video_ids: list,
    return_dict: dict,
):
    device = torch.device(f"cuda:{rank}")
    print(f"[Rank {rank}] Loading Qwen-Embedding on {device}...")

    tokenizer = AutoTokenizer.from_pretrained(
        exp_data['_model_path'], padding_side='left', local_files_only=True
    )
    model = AutoModel.from_pretrained(
        exp_data['_model_path'],
        local_files_only=True,
        trust_remote_code=True,
    ).to(device)
    model.eval()

    video_specs = {}
    query_texts = set()
    document_texts = set()

    for video_id in tqdm(video_ids, desc=f"Rank {rank}"):
        video_info = gt_data['videos'][video_id]
        video_total_frames = len(exp_data['videos'][video_id]['frames'])
        video_predictions = pred_data.get(video_id, {})
        trajectory_specs = []

        for traj_id, traj_info in video_info.items():
            gt_map = {int(a['frame']): a['action'] for a in traj_info['actions']}
            sorted_gt_frames = sorted(gt_map.keys())
            pred_map = {
                int(frame): action.strip()
                for frame, action in video_predictions.get(traj_id, {}).items()
                if is_new_action(action) and 0 <= int(frame) < video_total_frames
            }
            sorted_pred_frames = sorted(pred_map.keys())

            if not sorted_gt_frames:
                raise RuntimeError(f"No GT actions for ({video_id}, {traj_id})")

            change_points = sorted(
                {0, video_total_frames}
                | {f for f in sorted_gt_frames if 0 <= f < video_total_frames}
                | set(sorted_pred_frames)
            )
            segments = []
            for start_f, end_f in zip(change_points, change_points[1:]):
                duration = end_f - start_f
                if duration <= 0:
                    continue
                current_gt = find_active_action(gt_map, sorted_gt_frames, start_f)
                current_pred = find_active_action(pred_map, sorted_pred_frames, start_f)
                if current_gt is None:
                    continue
                gt_actions = current_gt if isinstance(current_gt, list) else [current_gt]
                segments.append((start_f, end_f, gt_actions, current_pred))
                if current_pred is not None:
                    query_texts.update(get_detailed_instruct(TASK, action) for action in gt_actions)
                    document_texts.add(current_pred)
            trajectory_specs.append((traj_id, segments))
        video_specs[video_id] = trajectory_specs

    query_embeddings = encode_texts(query_texts, tokenizer, model, exp_data['_batch_size'])
    document_embeddings = encode_texts(document_texts, tokenizer, model, exp_data['_batch_size'])

    local_video_results = {}
    local_all_details = []
    for video_id, trajectory_specs in video_specs.items():
        trajectory_averages = []
        for traj_id, segments in trajectory_specs:
            weighted_score = 0.0
            total_frames = 0
            for start_f, end_f, gt_actions, pred_action in segments:
                duration = end_f - start_f
                score = 0.0
                if pred_action is not None:
                    pred_embedding = document_embeddings[pred_action]
                    score = max(
                        torch.dot(
                            query_embeddings[get_detailed_instruct(TASK, action)], pred_embedding
                        ).item()
                        for action in gt_actions
                    )
                weighted_score += score * duration
                total_frames += duration
                local_all_details.append(
                    {
                        'video_id': video_id,
                        'traj_id': traj_id,
                        'frame_range': [start_f, end_f - 1],
                        'score': score,
                        'duration': duration,
                    }
                )
            trajectory_averages.append(weighted_score / total_frames if total_frames else 0.0)
        local_video_results[video_id] = (
            sum(trajectory_averages) / len(trajectory_averages) if trajectory_averages else 0.0
        )

    return_dict[rank] = {'video_averages': local_video_results, 'results': local_all_details}


def main():
    parser = argparse.ArgumentParser(
        description='Frame-level Multi-GPU Action Qwen-Similarity Evaluation'
    )
    parser.add_argument('--gt_file', type=str, required=True)
    parser.add_argument('--pred_file', type=str, required=True)
    parser.add_argument('--list_file', type=str, required=True)
    parser.add_argument('--output_log', type=str, default='qwen_similarity_frame_results.json')
    parser.add_argument('--num_gpus', type=int, default=torch.cuda.device_count())
    parser.add_argument(
        '--model_path',
        type=str,
        required=True,
        help='Local Qwen3-Embedding-8B directory.',
    )
    parser.add_argument('--batch_size', type=int, default=32)
    args = parser.parse_args()

    mp.set_start_method('spawn', force=True)
    expressions, actions = load_annotations(args.gt_file)
    gt_data = {'videos': actions}
    exp_data = {'videos': expressions}
    with open(args.pred_file, 'r') as f:
        predictions = json.load(f)['videos']
    pred_data = {
        video: {
            exp: {int(event['frame']): event['action'][0] for event in entry['actions']}
            for exp, entry in expressions.items()
        }
        for video, expressions in predictions.items()
    }
    exp_data['_model_path'] = args.model_path
    exp_data['_batch_size'] = args.batch_size

    with open(args.list_file, 'r', encoding='utf-8') as f:
        all_video_ids = [line.strip() for line in f if line.strip()]
    missing_gt = sorted(set(all_video_ids) - set(gt_data['videos']))
    if missing_gt:
        raise RuntimeError(f"Missing GT actions for {len(missing_gt)} videos from {args.list_file}")
    missing_metadata = sorted(set(all_video_ids) - set(exp_data['videos']))
    if missing_metadata:
        raise RuntimeError(f"Missing expression metadata for {len(missing_metadata)} videos")

    num_gpus = min(args.num_gpus, len(all_video_ids))
    if num_gpus <= 0:
        raise RuntimeError('No GPUs or GT videos available for evaluation.')
    manager = mp.Manager()
    return_dict = manager.dict()
    chunks = [all_video_ids[i::num_gpus] for i in range(num_gpus)]

    processes = [
        mp.Process(
            target=evaluate_actions_worker,
            args=(i, num_gpus, gt_data, pred_data, exp_data, chunks[i], return_dict),
        )
        for i in range(num_gpus)
    ]
    for p in processes:
        p.start()
    for p in processes:
        p.join()
        if p.exitcode != 0:
            raise RuntimeError(f"Similarity worker {p.pid} failed with exit code {p.exitcode}")

    all_video_averages = {}
    all_res = []
    for rank in range(num_gpus):
        if rank in return_dict:
            all_video_averages.update(return_dict[rank]['video_averages'])
            all_res.extend(return_dict[rank]['results'])

    if len(all_video_averages) != len(all_video_ids):
        raise RuntimeError(
            f"Incomplete similarity output: expected {len(all_video_ids)} videos, "
            f"got {len(all_video_averages)}"
        )
    avg_score = sum(all_video_averages.values()) / len(all_video_averages)

    print(
        f"\nAverage Qwen Similarity (averaged across {len(all_video_averages)} videos): {avg_score:.4f}"
    )
    atomic_json_dump(
        {
            'average_score': avg_score,
            'num_videos': len(all_video_averages),
            'video_details': all_video_averages,
            'details': all_res,
        },
        args.output_log,
    )


if __name__ == "__main__":
    main()
