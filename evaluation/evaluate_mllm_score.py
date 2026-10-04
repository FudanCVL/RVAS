from lesa.data import load_annotations

import json
import argparse
import torch
import re
import os
from pathlib import Path
from transformers import AutoModelForCausalLM, AutoTokenizer
from typing import List, Tuple
import torch.multiprocessing as mp
from tqdm import tqdm


def atomic_json_dump(data, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    with open(tmp_path, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_path, path)


def is_new_action(value):
    return isinstance(value, str) and value.strip().rstrip('.').lower() not in {
        '',
        'continue',
        'none',
        'invalid',
    }


def candidates_in_window(pred_frames, gt_frame, window_frames):
    candidates = []
    candidate_frames = []
    for frame, action in sorted((int(frame), action) for frame, action in pred_frames.items()):
        if gt_frame - window_frames <= frame <= gt_frame + window_frames and is_new_action(action):
            candidates.append(action.strip())
            candidate_frames.append(frame)
    return candidates, candidate_frames


def judge_action_equivalence_batch(
    model, tokenizer, pairs: List[Tuple[str, str]], prompt_template: str
) -> List[bool]:
    """使用 LM 批量判定动作是否等价"""
    if not pairs:
        return []

    batch_messages = []
    for gt, pred in pairs:
        prompt = prompt_template.format(query=gt, retrieved=pred)
        batch_messages.append([{"role": "user", "content": prompt}])

    inputs = tokenizer.apply_chat_template(
        batch_messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
        padding=True,
    ).to(model.device)

    with torch.no_grad():
        output_ids = model.generate(**inputs, max_new_tokens=64, do_sample=False)
        generated_ids_trimmed = [
            out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, output_ids)
        ]
        responses = tokenizer.batch_decode(generated_ids_trimmed, skip_special_tokens=True)

    results = []
    for response in responses:
        json_match = re.search(r'\{.*\}', response, re.DOTALL)
        if json_match is None:
            raise ValueError(f'Invalid judge response: {response!r}')
        try:
            res_json = json.loads(json_match.group(0))
        except json.JSONDecodeError as exc:
            raise ValueError(f'Invalid judge response: {response!r}') from exc
        label = res_json.get('label')
        if label not in ('SAME', 'NOT_SAME'):
            raise ValueError(f'Invalid judge label: {response!r}')
        results.append(label == 'SAME')
    return results


def evaluate_worker(
    rank: int,
    world_size: int,
    gt_data: dict,
    pred_data: dict,
    video_ids: list,
    return_dict: dict,
    args,
):
    device = torch.device(f"cuda:{rank}")
    print(f"[Rank {rank}] Loading model on {device}...")

    model = (
        AutoModelForCausalLM.from_pretrained(
            args.model_path, torch_dtype=torch.bfloat16, trust_remote_code=True
        )
        .eval()
        .to(device)
    )
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    tokenizer.padding_side = 'left'
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    task_prompt_template = """
You are an action equivalence judge for short, structured action commands.

Task:
Decide whether retrieved and query describe the SAME action for evaluation purposes.

Key idea:
- SAME if they are compatible descriptions of the same intended action, even if one is more general or more specific.
- NOT_SAME only when there is a clear conflict in operation, direction/location, or target object.

Rules for ACTION (operation) matching:
1) If the core operations conflict, output NOT_SAME.
   Examples: open vs close, remove vs put, pick up vs drop, left vs right.
2) If directions/locations conflict in a way that changes what to do, output NOT_SAME.
   Example: "turn left" vs "turn right" => NOT_SAME
3) For invalid predictions, like "None" or "Invalid", output NOT_SAME.

Rules for TARGET (object/entity) matching:
1) If targets are clearly different categories/entities, output NOT_SAME.
   Example: bottle vs tissues => NOT_SAME
2) If target identity is uncertain but descriptions do NOT contradict, prefer SAME.
   Example: "yellow box" vs "medicine box" => SAME
3) If target descriptions directly contradict (mutually exclusive attributes), output NOT_SAME.
   Example: "yellow box" vs "blue box" => NOT_SAME

Input:
query: {query}
retrieved: {retrieved}

Output JSON only:
{{"label":"SAME"|"NOT_SAME","rationale":"<=15 words"}}
    """

    local_results = []
    pair_buffer = []
    task_metadata = []

    print(f"[Rank {rank}] Collecting tasks from {len(video_ids)} videos...")
    for video_id in video_ids:
        video_predictions = pred_data.get(video_id, {})
        for traj_id in gt_data['videos'][video_id]:
            gt_actions_info = gt_data['videos'][video_id][traj_id]['actions']
            pred_frames = video_predictions.get(traj_id, {})

            for action_info in gt_actions_info:
                gt_frame = int(action_info['frame'])
                gt_action_list = action_info['action']
                candidates, candidate_frames = candidates_in_window(
                    pred_frames, gt_frame, args.window_frames
                )

                if not candidates:
                    local_results.append(
                        {
                            'video_id': video_id,
                            'traj_id': traj_id,
                            'gt_frame': gt_frame,
                            'gt_actions': gt_action_list,
                            'candidates': [],
                            'candidate_frames': [],
                            'acc_all': False,
                            'acc_any': False,
                            'reason': 'no new action in window',
                        }
                    )
                    continue

                res_idx = len(local_results)
                local_results.append(
                    {
                        'video_id': video_id,
                        'traj_id': traj_id,
                        'gt_frame': gt_frame,
                        'gt_actions': gt_action_list,
                        'candidates': candidates,
                        'candidate_frames': candidate_frames,
                        'match_scores': [[] for _ in range(len(candidates))],
                    }
                )

                for c_idx, cand in enumerate(candidates):
                    for gt_idx, gt in enumerate(gt_action_list):
                        pair_buffer.append((gt, cand))
                        task_metadata.append((res_idx, c_idx))

    if pair_buffer:
        print(
            f"[Rank {rank}] Starting batch inference for {len(pair_buffer)} pairs (batch_size={args.batch_size})..."
        )
        all_results = []
        for i in tqdm(range(0, len(pair_buffer), args.batch_size), desc=f"Inference Rank {rank}"):
            batch = pair_buffer[i : i + args.batch_size]
            results = judge_action_equivalence_batch(model, tokenizer, batch, task_prompt_template)
            all_results.extend(results)

        for (res_idx, c_idx), is_same in zip(task_metadata, all_results):
            local_results[res_idx]['match_scores'][c_idx].append(is_same)

    for res in local_results:
        if 'match_scores' in res:
            cand_matches = [any(gt_matches) for gt_matches in res['match_scores']]
            res['acc_all'] = all(cand_matches)
            res['acc_any'] = any(cand_matches)
            del res['match_scores']

    return_dict[rank] = local_results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--gt_file', type=str, required=True)
    parser.add_argument('--pred_file', type=str, required=True)
    parser.add_argument('--list_file', type=str, required=True)
    parser.add_argument('--model_path', type=str, required=True)
    parser.add_argument('--output_log', type=str, default='tools/mllm_score_results.json')
    parser.add_argument('--num_gpus', type=int, default=torch.cuda.device_count())
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument(
        '--window_frames', type=int, default=6, help='Half-width of the Acc@1s window at 6 FPS.'
    )
    args = parser.parse_args()

    try:
        mp.set_start_method('spawn', force=True)
    except RuntimeError:
        pass

    print("Loading data...")
    _, actions = load_annotations(args.gt_file)
    gt_data = {'videos': actions}
    with open(args.pred_file, 'r') as f:
        predictions = json.load(f)['videos']
    pred_data = {
        video: {
            exp: {int(event['frame']): event['action'][0] for event in entry['actions']}
            for exp, entry in expressions.items()
        }
        for video, expressions in predictions.items()
    }

    with open(args.list_file, 'r', encoding='utf-8') as f:
        all_video_ids = [line.strip() for line in f if line.strip()]
    missing_gt = sorted(set(all_video_ids) - set(gt_data['videos']))
    if missing_gt:
        raise RuntimeError(f"Missing GT actions for {len(missing_gt)} videos from {args.list_file}")
    num_gpus = min(args.num_gpus, len(all_video_ids))
    if num_gpus <= 0:
        raise RuntimeError('No GPUs or GT videos available for evaluation.')

    manager = mp.Manager()
    return_dict = manager.dict()
    chunks = [all_video_ids[i::num_gpus] for i in range(num_gpus)]

    processes = []
    for rank in range(num_gpus):
        p = mp.Process(
            target=evaluate_worker,
            args=(rank, num_gpus, gt_data, pred_data, chunks[rank], return_dict, args),
        )
        p.start()
        processes.append(p)

    for p in processes:
        p.join()
        if p.exitcode != 0:
            raise RuntimeError(f"Evaluation worker {p.pid} failed with exit code {p.exitcode}")

    all_results = []
    for rank in range(num_gpus):
        if rank in return_dict:
            all_results.extend(return_dict[rank])

    total = len(all_results)
    expected_total = sum(
        len(traj['actions'])
        for video_id in all_video_ids
        for traj in gt_data['videos'][video_id].values()
    )
    if total != expected_total:
        raise RuntimeError(
            f"Incomplete metric output: expected {expected_total} GT action points, got {total}"
        )
    acc_all_cnt = sum(1 for r in all_results if r.get('acc_all', False))
    acc_any_cnt = sum(1 for r in all_results if r.get('acc_any', False))

    metrics = {
        'overall_acc_all': acc_all_cnt / total if total > 0 else 0,
        'overall_acc_any': acc_any_cnt / total if total > 0 else 0,
        'total_action_points': total,
    }

    print(
        f"\nFinal Metrics: Acc-All: {metrics['overall_acc_all']:.4f}, Acc-Any: {metrics['overall_acc_any']:.4f}"
    )

    atomic_json_dump({'metrics': metrics, 'results': all_results}, args.output_log)


if __name__ == "__main__":
    main()
