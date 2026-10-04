from lesa.data import load_masks
import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, Tuple, List
import multiprocessing as mp
import re

import numpy as np
from pycocotools import mask as maskUtils
import cv2

def die(msg: str):
    print(f"[ERROR] {msg}", file=sys.stderr)
    sys.exit(1)


def decode_rle(rle_obj: Dict) -> np.ndarray:
    """
    Decode a COCO-style RLE object into a binary mask (H,W) of dtype bool.
    rle_obj: {"size":[H,W], "counts": str or list of ints}
    """
    h, w = int(rle_obj["size"][0]), int(rle_obj["size"][1])
    counts = rle_obj["counts"]
    rle = {"size": [h, w], "counts": counts}
    m = maskUtils.decode(rle)
    if m.ndim == 3:
        m = m[:, :, 0]
    return m.astype(bool)


def mask_union(masks: List[np.ndarray], shape: Tuple[int, int]) -> np.ndarray:
    if not masks:
        return np.zeros(shape, dtype=bool)
    out = np.zeros(shape, dtype=bool)
    for m in masks:
        out |= m.astype(bool)
    return out


def iou_j(g: np.ndarray, p: np.ndarray) -> float:
    inter = np.logical_and(g, p).sum()
    union = np.logical_or(g, p).sum()
    if union == 0:
        return 1.0 if inter == 0 else 0.0
    return float(inter) / float(union)


def boundary_map(mask: np.ndarray) -> np.ndarray:
    """Get 1-pixel thick boundary of a binary mask using morphological gradient."""
    mask_u8 = mask.astype(np.uint8) * 255
    kernel = np.ones((3, 3), np.uint8)
    dil = cv2.dilate(mask_u8, kernel, iterations=1)
    ero = cv2.erode(mask_u8, kernel, iterations=1)
    grad = (dil - ero) > 0
    return grad.astype(np.uint8)


def f_boundary(g: np.ndarray, p: np.ndarray) -> float:
    h, w = g.shape
    diag = np.sqrt(h * h + w * w)
    tol = max(1, int(round(0.0075 * diag)))

    gb = boundary_map(g)
    pb = boundary_map(p)

    if tol > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * tol + 1, 2 * tol + 1))
        gb_d = cv2.dilate(gb, k, iterations=1)
        pb_d = cv2.dilate(pb, k, iterations=1)
    else:
        gb_d, pb_d = gb, pb

    tp_p = (pb.astype(bool) & gb_d.astype(bool)).sum()
    tp_g = (gb.astype(bool) & pb_d.astype(bool)).sum()

    pb_sum = pb.sum()
    gb_sum = gb.sum()

    precision = tp_p / pb_sum if pb_sum > 0 else (1.0 if gb_sum == 0 else 0.0)
    recall = tp_g / gb_sum if gb_sum > 0 else (1.0 if pb_sum == 0 else 0.0)

    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall + 1e-12)


def load_gt(gt_path: Path) -> Dict[str, Dict[str, Dict]]:
    return load_masks(gt_path)


def unwrap_prediction_struct(d: Dict) -> Dict[str, Dict]:
    """
    Ensure structure is frame_id -> rle.
    Some files may be {video_name: {frame_id: rle}}; in that case unwrap.
    """
    if not d:
        return d
    sample_val = next(iter(d.values()))
    if isinstance(sample_val, dict) and "counts" in sample_val and "size" in sample_val:
        return d
    if len(d) == 1:
        inner = next(iter(d.values()))
        if isinstance(inner, dict):
            return inner
    return d


def compute_for_video(
    video_name: str,
    gt_video: Dict[str, Dict],
    pred_path: Path,
) -> List[Dict]:
    frame_ids = set()
    for obj_id, frames in gt_video.items():
        frame_ids.update(frames.keys())
    frame_ids = sorted(frame_ids)

    gt_union_cache: Dict[str, np.ndarray] = {}
    any_rle = None
    for obj_id, frames in gt_video.items():
        if frames:
            any_rle = next(iter(frames.values()))
            break
    if any_rle is None:
        raise ValueError(f'No mask annotations for video {video_name}')

    H, W = int(any_rle["size"][0]), int(any_rle["size"][1])

    for fid in frame_ids:
        masks = []
        for obj_id, frames in gt_video.items():
            rle = frames.get(fid)
            if rle is None:
                continue
            masks.append(decode_rle(rle))
        gt_union_cache[fid] = mask_union(masks, (H, W))

    results = []

    def _frame_key(s: str):
        m = re.search(r"\d+", str(s))
        return int(m.group(0)) if m else str(s)

    exp_dirs = [p for p in pred_path.iterdir() if p.is_dir()]
    if not exp_dirs:
        exp_dirs = [pred_path]

    valid_suffix = {".png", ".bmp", ".gif", ".tif", ".tiff"}
    for exp_dir in exp_dirs:
        exp_id = exp_dir.name if exp_dir != pred_path else "default"

        mask_files = [
            f for f in exp_dir.iterdir() if f.is_file() and f.suffix.lower() in valid_suffix
        ]
        pred_map = {f.stem: f for f in mask_files}
        num_pred_frames = len(pred_map)

        j_list, f_list = [], []
        for fid in frame_ids:
            g = gt_union_cache[fid]
            pred_file = pred_map.get(str(fid), None)
            if pred_file is None:
                p = np.zeros((H, W), dtype=bool)
            else:
                pm = cv2.imread(str(pred_file), cv2.IMREAD_GRAYSCALE)
                if pm is None:
                    raise ValueError(f'Cannot read predicted mask: {pred_file}')
                if pm.shape != (H, W):
                    pm = cv2.resize(
                        pm.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST
                    )
                p = pm > 0

            j_list.append(iou_j(g, p))
            f_list.append(f_boundary(g, p))

        if j_list:
            j_mean = float(np.mean(j_list))
            f_mean = float(np.mean(f_list))
            jf_mean = float(0.5 * (j_mean + f_mean))
            results.append(
                {
                    "video": video_name,
                    "exp_id": exp_id,
                    "num_frames": len(frame_ids),
                    "num_pred_frames": num_pred_frames,
                    "J_mean": j_mean,
                    "F_mean": f_mean,
                    "JF_mean": jf_mean,
                }
            )
    return results


def _worker(task):
    return compute_for_video(*task)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gt", required=True, type=str, help="Path to GT JSON file.")
    parser.add_argument("--results_dir", required=True, type=str, help="Path to results directory.")
    parser.add_argument("--out", default="jf_metrics.csv", type=str, help="Output CSV path.")
    parser.add_argument("--list_file", default=None, type=str, help="Output CSV path.")
    parser.add_argument(
        "--num_workers",
        type=int,
        default=min(32, os.cpu_count() or 4),
        help="Number of worker processes.",
    )
    args = parser.parse_args()

    gt_path = Path(args.gt)
    results_dir = Path(args.results_dir)
    out_csv = Path(args.out)

    if not gt_path.exists():
        die(f"GT file not found: {gt_path}")
    if not results_dir.exists():
        die(f"Results directory not found: {results_dir}")

    gt_all = load_gt(gt_path)
    if args.list_file:
        with open(args.list_file, 'r') as f:
            subset_videos = [line.strip() for line in f if line.strip()]
        gt_all = {video: gt_all[video] for video in subset_videos}

    rows: List[Dict] = []
    n_workers = max(1, int(args.num_workers))
    tasks = ((vid, gt_video, results_dir / vid) for vid, gt_video in gt_all.items())
    with mp.Pool(n_workers) as pool:
        for item in pool.imap_unordered(_worker, tasks):
            rows.extend(item)

    if not rows:
        die("No metrics computed. Please check your inputs.")

    J_all = [r["J_mean"] for r in rows]
    F_all = [r["F_mean"] for r in rows]
    JF_all = [r["JF_mean"] for r in rows]
    num_pred_all = [r.get("num_pred_frames", 0) for r in rows]

    overall = {
        "video": "OVERALL_AVG",
        "exp_id": "-",
        "num_frames": int(np.sum([r["num_frames"] for r in rows])),
        "num_pred_frames": int(np.sum(num_pred_all)),
        "J_mean": float(np.mean(J_all)),
        "F_mean": float(np.mean(F_all)),
        "JF_mean": float(np.mean(JF_all)),
    }
    rows.append(overall)

    import csv

    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "video",
                "exp_id",
                "num_frames",
                "num_pred_frames",
                "J_mean",
                "F_mean",
                "JF_mean",
            ],
        )
        writer.writeheader()
        for r in rows:
            writer.writerow(r)

    print(f"Wrote metrics to: {out_csv}")


if __name__ == "__main__":
    main()
