#!/usr/bin/env python3
"""Compute foreground IoU by pooling visible-frame counts per video, then averaging videos.

Missing predictions count as empty masks."""

from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, Iterable, Tuple

from lesa.data import load_masks

import cv2
import numpy as np
from PIL import Image
from pycocotools import mask as mask_utils


IMAGE_SUFFIXES = (".png", ".bmp", ".gif", ".tif", ".tiff")


def parse_method(value: str) -> Tuple[str, Path]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("--method must be NAME=outputs/lesa-val/masks")
    name, path = value.split("=", 1)
    if not name or not path:
        raise argparse.ArgumentTypeError("--method must be NAME=outputs/lesa-val/masks")
    return name, Path(path)


def safe_iou(counts: np.ndarray) -> float:
    denominator = int(counts.sum())
    return float(counts[0] / denominator) if denominator else 1.0


def decode_rle(rle: Dict) -> np.ndarray:
    mask = mask_utils.decode({"size": rle["size"], "counts": rle["counts"]})
    if mask.ndim == 3:
        mask = mask[..., 0]
    return mask.astype(bool)


def load_prediction(path_without_suffix: Path, shape: Tuple[int, int]) -> Tuple[np.ndarray, bool]:
    path = None
    for suffix in IMAGE_SUFFIXES:
        candidate = path_without_suffix.with_suffix(suffix)
        if candidate.exists():
            path = candidate
            break
    if path is None:
        return np.zeros(shape, dtype=bool), False
    value = np.asarray(Image.open(path))
    if value.ndim == 3:
        value = value[..., 0]
    if value.shape != shape:
        value = cv2.resize(
            value.astype(np.uint8),
            (shape[1], shape[0]),
            interpolation=cv2.INTER_NEAREST,
        )
    return value > 0, True


def atomic_dump(data: Dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2)
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def confusion(prediction: np.ndarray, ground_truth: np.ndarray) -> np.ndarray:
    return np.asarray(
        [
            np.logical_and(prediction, ground_truth).sum(),
            np.logical_and(prediction, ~ground_truth).sum(),
            np.logical_and(~prediction, ground_truth).sum(),
        ],
        dtype=np.int64,
    )


def evaluate_video(
    video_id: str,
    gt_video: Dict,
    expression_ids: Iterable[str],
    methods: Dict[str, Path],
) -> Dict:
    frame_ids = sorted({frame_id for frames in gt_video.values() for frame_id in frames})
    if not frame_ids:
        return {
            "video": video_id,
            "eligible": False,
            "reason": "no ground-truth annotation frames",
            "expressions": len(list(expression_ids)),
            "visible_frames": 0,
            "expected_visible_expression_frames": 0,
            "methods": {},
        }
    sample_rle = next(rle for frames in gt_video.values() for rle in frames.values())
    shape = tuple(int(value) for value in sample_rle["size"])

    visible_ground_truth = {}
    for frame_id in frame_ids:
        mask = np.zeros(shape, dtype=bool)
        for frames in gt_video.values():
            rle = frames.get(frame_id)
            if rle is not None:
                mask |= decode_rle(rle)
        if mask.any():
            visible_ground_truth[frame_id] = mask

    expression_ids = [str(expression_id) for expression_id in expression_ids]
    expected = len(expression_ids) * len(visible_ground_truth)
    output = {
        "video": video_id,
        "eligible": bool(visible_ground_truth),
        "expressions": len(expression_ids),
        "visible_frames": len(visible_ground_truth),
        "expected_visible_expression_frames": expected,
        "methods": {},
    }
    if not visible_ground_truth:
        output["reason"] = "no ground-truth-visible frames"
        return output

    for method_name, prediction_root in methods.items():
        video_counts = np.zeros(3, dtype=np.int64)
        expression_ious = []
        frame_ious = []
        present = 0
        nonempty = 0
        for expression_id in expression_ids:
            expression_counts = np.zeros(3, dtype=np.int64)
            for frame_id, ground_truth in visible_ground_truth.items():
                prediction, exists = load_prediction(
                    prediction_root / video_id / expression_id / frame_id,
                    shape,
                )
                present += int(exists)
                nonempty += int(prediction.any())
                counts = confusion(prediction, ground_truth)
                expression_counts += counts
                video_counts += counts
                frame_ious.append(safe_iou(counts))
            expression_ious.append(safe_iou(expression_counts))

        output["methods"][method_name] = {
            "counts": video_counts.tolist(),
            "video_pixel_iou": safe_iou(video_counts),
            "expression_macro_pixel_iou": float(np.mean(expression_ious))
            if expression_ious
            else None,
            "frame_macro_iou": float(np.mean(frame_ious)) if frame_ious else None,
            "present_prediction_frames": present,
            "nonempty_prediction_frames": nonempty,
        }
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gt", required=True)
    parser.add_argument("--expressions", required=True)
    parser.add_argument("--list-file", required=True)
    parser.add_argument("--method", action="append", required=True, type=parse_method)
    parser.add_argument("--out", required=True)
    parser.add_argument("--num-workers", type=int, default=8)
    args = parser.parse_args()

    methods = dict(args.method)
    missing = [str(path) for path in methods.values() if not path.exists()]
    if missing:
        parser.error(f"prediction directories do not exist: {missing}")

    gt_all = load_masks(args.gt)
    expressions_all = json.load(open(args.expressions, encoding="utf-8"))["videos"]
    videos = [line.strip() for line in open(args.list_file, encoding="utf-8") if line.strip()]

    def run(video_id: str) -> Dict:
        return evaluate_video(
            video_id,
            gt_all[video_id],
            expressions_all[video_id]["expressions"].keys(),
            methods,
        )

    with ThreadPoolExecutor(max_workers=max(1, args.num_workers)) as executor:
        per_video = list(executor.map(run, videos))

    eligible_videos = [item for item in per_video if item["eligible"]]

    result = {
        "protocol": {
            "frame_filter": "ground-truth foreground is non-empty",
            "within_video": "pool TP/FP/FN over all retained expressions and frames",
            "across_videos": "unweighted arithmetic mean of per-video foreground IoU",
            "missing_prediction": "empty mask",
        },
        "videos": len(videos),
        "eligible_videos": len(eligible_videos),
        "excluded_videos": [item["video"] for item in per_video if not item["eligible"]],
        "methods": {},
        "per_video": per_video,
    }

    for method_name in methods:
        rows = [item["methods"][method_name] for item in eligible_videos]
        counts = np.sum([row["counts"] for row in rows], axis=0, dtype=np.int64)
        expected = sum(item["expected_visible_expression_frames"] for item in eligible_videos)
        present = sum(row["present_prediction_frames"] for row in rows)
        result["methods"][method_name] = {
            "jfg_video_macro": float(np.mean([row["video_pixel_iou"] for row in rows])),
            "jfg_global_pixel_micro_diagnostic": safe_iou(counts),
            "jfg_video_macro_expression_macro_diagnostic": float(
                np.mean([row["expression_macro_pixel_iou"] for row in rows])
            ),
            "jfg_video_macro_frame_macro_diagnostic": float(
                np.mean([row["frame_macro_iou"] for row in rows])
            ),
            "visible_counts": {"tp": int(counts[0]), "fp": int(counts[1]), "fn": int(counts[2])},
            "expected_visible_expression_frames": expected,
            "present_prediction_frames": present,
            "prediction_coverage": float(present / expected) if expected else 1.0,
            "nonempty_prediction_frames": sum(row["nonempty_prediction_frames"] for row in rows),
        }

    output_path = Path(args.out)
    atomic_dump(result, output_path)
    print(json.dumps({"videos": result["videos"], "methods": result["methods"]}, indent=2))


if __name__ == "__main__":
    main()
