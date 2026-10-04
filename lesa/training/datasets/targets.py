from bisect import bisect_left, bisect_right
from .trajectory import PlanningTrajectoryDataset, SegmentationTrajectoryDataset
from .utils import generate_fid_idx_dict


def pending_response_targets(
    action_indices, start_index, terminal_index, calibration_index=None
):
    events = sorted(action_indices)
    initial_reference = bisect_left(events, start_index) - 1
    response_reference = (
        bisect_right(events, calibration_index) - 1
        if calibration_index is not None
        else initial_reference
    )
    targets = []
    for frame in range(start_index, terminal_index + 1):
        reference = (
            response_reference
            if calibration_index is not None and frame > calibration_index
            else initial_reference
        )
        active_event = bisect_right(events, frame) - 1
        targets.append(float(active_event >= 0 and active_event != reference))
    return targets


class PendingResponseMixin:
    def build_trajectory(self, meta):
        trajectory = super().build_trajectory(meta)
        (frame_to_idx, _) = generate_fid_idx_dict(
            [str(frame) for frame in meta["frames"]]
        )
        actions = self.action_datas[meta["video"]][meta["exp_id"]]["actions"]
        event_indices = [
            frame_to_idx[str(action["frame"])]
            for action in actions
            if str(action["frame"]) in frame_to_idx
        ]
        calibration_index = (
            frame_to_idx[str(trajectory["calibration_fid"])]
            if trajectory["has_calibration"]
            else None
        )
        trajectory["done_labels"] = pending_response_targets(
            event_indices,
            trajectory["trajectory_start_index"],
            trajectory["terminal_index"],
            calibration_index,
        )
        trajectory["controller_supervision"] = "pending_response"
        return trajectory


class PlanningTrainDataset(PendingResponseMixin, PlanningTrajectoryDataset):
    pass


class SegmentationTrainDataset(PendingResponseMixin, SegmentationTrajectoryDataset):
    pass
