from __future__ import annotations

import copy
import os
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np

from .planning import PlanningDataset
from .segmentation import SegmentationDataset
from .utils import generate_fid_idx_dict


def _action_text(action: Dict[str, Any], rng: np.random.Generator) -> str:
    values = action.get("action", "none")
    if not isinstance(values, (list, tuple)):
        return str(values)
    if not values:
        return "none"
    return str(values[int(rng.integers(0, len(values)))])


class TrajectoryMixin:
    def __init__(
        self,
        *args,
        calibration_probability: float = 0.7,
        calibration_gap_bins: Sequence[Tuple[int, int, float]] = (
            (1, 9, 0.25),
            (10, 25, 0.25),
            (26, 40, 0.5),
        ),
        calibration_warmup_range: Tuple[int, int] = (32, 48),
        no_calibration_length_range: Tuple[int, int] = (48, 96),
        no_calibration_long_fraction: float = 0.5,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.calibration_probability = calibration_probability
        self.calibration_gap_bins = calibration_gap_bins
        self.calibration_warmup_range = calibration_warmup_range
        self.no_calibration_length_range = no_calibration_length_range
        self.no_calibration_long_fraction = no_calibration_long_fraction
        for sample_index, meta in enumerate(self.text_data):
            meta["trajectory_sample_index"] = sample_index
        self._assign_trajectory_modes()

    def _trajectory_rng(self, meta: Dict[str, Any]) -> np.random.Generator:
        index = int(meta["trajectory_sample_index"])
        return np.random.default_rng(
            np.random.SeedSequence([int(self.sampling_seed), index, 3])
        )

    def _maximum_calibration_gap(self, meta: Dict[str, Any]) -> int:
        frames = [str(frame) for frame in meta.get("frames") or []]
        (frame_to_idx, _) = generate_fid_idx_dict(frames)
        terminal_index = frame_to_idx[str(meta["frame_id"])]
        actions = self.action_datas[meta["video"]][meta["exp_id"]]["actions"]
        action_indices = [
            frame_to_idx[str(action["frame"])]
            for action in actions
            if str(action.get("frame")) in frame_to_idx
        ]
        return terminal_index - min(action_indices)

    def _assign_trajectory_modes(self) -> None:
        total = len(self.text_data)
        target_calibration = int(round(total * self.calibration_probability))
        maximum_gaps = [self._maximum_calibration_gap(meta) for meta in self.text_data]
        terminal_indices = []
        for meta in self.text_data:
            frames = [str(frame) for frame in meta.get("frames") or []]
            (frame_to_idx, _) = generate_fid_idx_dict(frames)
            terminal_indices.append(frame_to_idx[str(meta["frame_id"])])
        eligible = [index for (index, gap) in enumerate(maximum_gaps) if gap >= 1]
        target_calibration = min(target_calibration, len(eligible))
        rng = np.random.default_rng(
            np.random.SeedSequence([int(self.sampling_seed), 3003])
        )
        target_no_calibration = total - target_calibration
        target_long_no_calibration = int(
            round(target_no_calibration * self.no_calibration_long_fraction)
        )
        long_threshold = self.no_calibration_length_range[0]
        already_forced_long = sum(
            (
                maximum_gaps[index] < 1
                and terminal_indices[index] + 1 >= long_threshold
                for index in range(total)
            )
        )
        reserve_needed = max(0, target_long_no_calibration - already_forced_long)
        long_eligible = [
            index for index in eligible if terminal_indices[index] + 1 >= long_threshold
        ]
        rng.shuffle(long_eligible)
        reserve_count = min(
            reserve_needed,
            len(long_eligible),
            max(0, len(eligible) - target_calibration),
        )
        reserved_no_calibration = set(long_eligible[:reserve_count])
        eligible = [index for index in eligible if index not in reserved_no_calibration]
        weights = np.asarray(
            [item[2] for item in self.calibration_gap_bins], dtype=np.float64
        )
        exact = weights / weights.sum() * target_calibration
        bucket_targets = np.floor(exact).astype(np.int64)
        remainder = target_calibration - int(bucket_targets.sum())
        if remainder:
            order = np.argsort(-(exact - bucket_targets))
            for index in order[:remainder]:
                bucket_targets[index] += 1
        assignment: Dict[int, int] = {}
        available = set(eligible)
        for bucket_index in sorted(
            range(len(self.calibration_gap_bins)),
            key=lambda index: self.calibration_gap_bins[index][0],
            reverse=True,
        ):
            (low, _, _) = self.calibration_gap_bins[bucket_index]
            candidates = [index for index in available if maximum_gaps[index] >= low]
            rng.shuffle(candidates)
            warmup_low = self.calibration_warmup_range[0]
            candidates.sort(
                key=lambda index: terminal_indices[index] - low < warmup_low - 1
            )
            take = min(int(bucket_targets[bucket_index]), len(candidates))
            for index in candidates[:take]:
                assignment[index] = bucket_index
                available.remove(index)
        missing = target_calibration - len(assignment)
        if missing:
            candidates = list(available)
            rng.shuffle(candidates)
            for index in candidates[:missing]:
                feasible_buckets = [
                    bucket_index
                    for (bucket_index, (low, _, _)) in enumerate(
                        self.calibration_gap_bins
                    )
                    if maximum_gaps[index] >= low
                ]
                assignment[index] = max(
                    feasible_buckets,
                    key=lambda bucket_index: self.calibration_gap_bins[bucket_index][0],
                )
        for index, meta in enumerate(self.text_data):
            bucket_index = assignment.get(index)
            meta["trajectory_has_calibration"] = bucket_index is not None
            meta["trajectory_gap_bucket_index"] = bucket_index
            meta["trajectory_maximum_calibration_gap"] = maximum_gaps[index]
            meta["trajectory_reserved_long_no_calibration"] = (
                index in reserved_no_calibration
            )

    @staticmethod
    def _latest_action(
        actions: Sequence[Dict[str, Any]],
        frame_to_idx: Dict[str, int],
        frame_index: int,
        *,
        inclusive: bool,
    ) -> Optional[Dict[str, Any]]:
        selected = None
        for action in actions:
            action_index = frame_to_idx.get(str(action.get("frame")))
            if action_index is None:
                continue
            if action_index < frame_index or (
                inclusive and action_index == frame_index
            ):
                selected = action
            elif action_index > frame_index or not inclusive:
                break
        return selected

    def _sample_gap(
        self,
        rng: np.random.Generator,
        maximum_gap: int,
        bucket_index: int,
        terminal_index: int,
    ) -> Tuple[int, str]:
        (low, high, _) = self.calibration_gap_bins[bucket_index]
        high = min(high, maximum_gap)
        warmup_low = self.calibration_warmup_range[0]
        full_warmup_high = terminal_index - (warmup_low - 1)
        if full_warmup_high >= low:
            high = min(high, full_warmup_high)
        gap = int(rng.integers(low, high + 1))
        return (gap, f"{low}-{self.calibration_gap_bins[bucket_index][1]}")

    def build_trajectory(self, meta: Dict[str, Any]) -> Dict[str, Any]:
        video = meta["video"]
        exp_id = meta["exp_id"]
        frames = [str(frame) for frame in meta.get("frames") or []]
        (frame_to_idx, _) = generate_fid_idx_dict(frames)
        terminal_fid = str(meta["frame_id"])
        terminal_index = frame_to_idx[terminal_fid]
        actions = [
            copy.deepcopy(action)
            for action in self.action_datas[video][exp_id]["actions"]
            if str(action.get("frame")) in frame_to_idx
        ]
        actions.sort(key=lambda action: frame_to_idx[str(action["frame"])])
        first_action_index = frame_to_idx[str(actions[0]["frame"])]
        rng = self._trajectory_rng(meta)
        maximum_gap = terminal_index - first_action_index
        has_calibration = bool(meta["trajectory_has_calibration"])
        bucket_index = meta.get("trajectory_gap_bucket_index")
        if has_calibration:
            (gap, gap_bin) = self._sample_gap(
                rng, maximum_gap, int(bucket_index), terminal_index
            )
        else:
            (gap, gap_bin) = (None, "none")
        calibration_index = None
        calibration_fid = None
        calibration_action = None
        if has_calibration:
            calibration_index = terminal_index - int(gap)
            calibration_fid = frames[calibration_index]
            (warmup_low, warmup_high) = self.calibration_warmup_range
            warmup = int(rng.integers(warmup_low, warmup_high + 1))
            start_index = max(0, calibration_index - warmup + 1)
            current_action = self._latest_action(
                actions, frame_to_idx, calibration_index, inclusive=True
            )
            if current_action is None:
                has_calibration = False
            else:
                calibration_action = _action_text(current_action, rng)
        if not has_calibration:
            (length_low, length_high) = self.no_calibration_length_range
            requested_length = int(rng.integers(length_low, length_high + 1))
            start_index = max(0, terminal_index - requested_length + 1)
            gap = None
            gap_bin = "none"
            calibration_index = None
            calibration_fid = None
            calibration_action = None
        initial_action = self._latest_action(
            actions, frame_to_idx, start_index, inclusive=False
        )
        initial_action_text = (
            _action_text(initial_action, rng) if initial_action is not None else "none"
        )
        trajectory_fids = frames[start_index : terminal_index + 1]
        calibrate_position = (
            calibration_index - start_index if has_calibration else None
        )
        sigma = float(self.trigger_p_sigma)
        action_indices = [frame_to_idx[str(action["frame"])] for action in actions]
        p_targets = []
        for frame_index in range(start_index, terminal_index + 1):
            candidates = action_indices
            if has_calibration and frame_index > calibration_index:
                candidates = [
                    index for index in action_indices if index > calibration_index
                ]
            value = max(
                (
                    np.exp(-((frame_index - boundary) ** 2) / (2.0 * sigma * sigma))
                    for boundary in candidates
                ),
                default=0.0,
            )
            p_targets.append(float(value))
        visibility = self.mask_label_dict.get(video, {})
        v_targets = [float(visibility.get(fid, 0.0)) for fid in trajectory_fids]
        return {
            "sample_index": int(meta["trajectory_sample_index"]),
            "video": video,
            "exp_id": exp_id,
            "terminal_fid": terminal_fid,
            "terminal_index": terminal_index,
            "trajectory_start_fid": trajectory_fids[0],
            "trajectory_start_index": start_index,
            "trajectory_fids": trajectory_fids,
            "trajectory_length": len(trajectory_fids),
            "has_calibration": bool(has_calibration),
            "calibration_fid": calibration_fid,
            "calibration_position": calibrate_position,
            "pre_calibration_frames": calibrate_position + 1
            if has_calibration
            else None,
            "post_calibration_frames": terminal_index - calibration_index
            if has_calibration
            else None,
            "calibration_to_terminal_gap": gap,
            "calibration_gap_bin": gap_bin,
            "initial_action_text": initial_action_text,
            "calibration_action_text": calibration_action,
            "done_labels": p_targets,
            "presence_labels": v_targets,
        }

    def dataset_map_fn(self, data_dict, select_k=5):
        mapped = super().dataset_map_fn(data_dict, select_k=select_k)
        if mapped is None:
            return None
        trajectory = self.build_trajectory(data_dict)
        mapped["memory_images"] = [
            os.path.join(trajectory["video"], f"{fid}.jpg")
            for fid in trajectory["trajectory_fids"]
        ]
        mapped["done_labels"] = trajectory["done_labels"]
        mapped["presence_label"] = trajectory["presence_labels"]
        mapped["action_text"] = trajectory["initial_action_text"]
        mapped["memory_calibrate_at"] = (
            [trajectory["calibration_position"]]
            if trajectory["has_calibration"]
            else []
        )
        if trajectory["has_calibration"]:
            mapped["current_action_text"] = trajectory["calibration_action_text"]
        else:
            mapped.pop("current_action_text", None)
        return mapped


class PlanningTrajectoryDataset(TrajectoryMixin, PlanningDataset):
    pass


class SegmentationTrajectoryDataset(TrajectoryMixin, SegmentationDataset):
    pass
