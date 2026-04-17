from dataclasses import dataclass
from math import hypot
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np


BBox = Tuple[int, int, int, int]


def _as_int_bbox(bbox: Sequence[float]):
    if len(bbox) != 4:
        raise ValueError("bbox must have exactly 4 values: [x, y, w, h]")
    x, y, w, h = bbox
    return (
        int(round(float(x))),
        int(round(float(y))),
        int(round(float(w))),
        int(round(float(h))),
    )


def bbox_center(bbox: BBox):
    x, y, w, h = bbox
    return (x + w * 0.5, y + h * 0.5)


def bbox_center_bottom(bbox: BBox):
    return bbox_center(bbox)


def bbox_iou(box_a: BBox, box_b: BBox):
    ax1, ay1, aw, ah = box_a
    bx1, by1, bw, bh = box_b

    ax2 = ax1 + aw
    ay2 = ay1 + ah
    bx2 = bx1 + bw
    by2 = by1 + bh

    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)

    if inter_x2 <= inter_x1 or inter_y2 <= inter_y1:
        return 0.0

    inter_area = float((inter_x2 - inter_x1) * (inter_y2 - inter_y1))
    area_a = float(max(1, aw * ah))
    area_b = float(max(1, bw * bh))
    union_area = area_a + area_b - inter_area
    return inter_area / union_area if union_area > 0 else 0.0


def _bbox_from_center(center_x: float, center_y: float, width: int, height: int):
    width = max(1, int(round(width)))
    height = max(1, int(round(height)))
    x = center_x - width * 0.5
    y = center_y - height * 0.5
    return _as_int_bbox((x, y, width, height))


def _normalize_detection(detection):
    if isinstance(detection, dict):
        if "bbox" in detection:
            bbox = _as_int_bbox(detection["bbox"])
        else:
            bbox = _as_int_bbox(
                (
                    detection["x"],
                    detection["y"],
                    detection["w"],
                    detection["h"],
                )
            )
        return {
            "bbox": bbox,
            "lane_id": detection.get("lane_id"),
            "score": float(detection.get("score", 1.0)),
        }

    if isinstance(detection, (list, tuple, np.ndarray)):
        bbox = _as_int_bbox(detection[:4])
        lane_id = None
        score = 1.0
        if len(detection) >= 5:
            lane_id = detection[4]
        if len(detection) >= 6:
            score = float(detection[5])
        return {
            "bbox": bbox,
            "lane_id": lane_id,
            "score": score,
        }

    raise TypeError("Unsupported detection format")


class SimpleKalmanFilter:
    """Minimal constant-velocity Kalman filter for 2D centroid tracking."""

    def __init__(
        self,
        dt: float = 1.0,
        process_noise: float = 1e-2,
        measurement_noise: float = 1e-1,
    ):
        self.dt = float(dt)
        self.x = np.zeros((4, 1), dtype=np.float32)

        self.A = np.array(
            [
                [1.0, 0.0, self.dt, 0.0],
                [0.0, 1.0, 0.0, self.dt],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float32,
        )
        self.H = np.array(
            [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
            ],
            dtype=np.float32,
        )
        self.Q = np.eye(4, dtype=np.float32) * np.float32(process_noise)
        self.R = np.eye(2, dtype=np.float32) * np.float32(measurement_noise)
        self.P = np.eye(4, dtype=np.float32)

    def set_state(self, center_x: float, center_y: float):
        self.x = np.array(
            [[center_x], [center_y], [0.0], [0.0]],
            dtype=np.float32,
        )

    def predict(self):
        self.x = self.A @ self.x
        self.P = self.A @ self.P @ self.A.T + self.Q
        return self.x[:2].copy()

    def update(self, measurement: Sequence[float]):
        z = np.array(measurement, dtype=np.float32).reshape(2, 1)
        s = self.H @ self.P @ self.H.T + self.R
        k = self.P @ self.H.T @ np.linalg.inv(s)
        self.x = self.x + k @ (z - self.H @ self.x)
        self.P = (np.eye(4, dtype=np.float32) - k @ self.H) @ self.P
        return self.x[:2].copy()


@dataclass
class TrackView:
    track_id: int
    bbox: BBox
    predicted_bbox: BBox
    lane_id: Optional[int]
    age: int
    total_hits: int
    hit_streak: int
    missed_frames: int
    confirmed: bool
    score: float
    trace: List[Tuple[float, float]]


class SimpleTrack:
    def __init__(
        self,
        track_id: int,
        detection: Dict[str, object],
        min_hits: int = 3,
        max_missed: int = 8,
        max_trace_length: int = 30,
        dt: float = 1.0,
        process_noise: float = 1e-2,
        measurement_noise: float = 1e-1,
    ):
        bbox = detection["bbox"]

        self.track_id = int(track_id)
        self.lane_id = detection.get("lane_id")
        self.score = float(detection.get("score", 1.0))
        self.min_hits = int(min_hits)
        self.max_missed = int(max_missed)
        self.max_trace_length = int(max_trace_length)

        self.age = 1
        self.total_hits = 1
        self.hit_streak = 1
        self.missed_frames = 0

        self._last_bbox = _as_int_bbox(bbox)
        self._predicted_bbox = self._last_bbox
        center_x, center_y = bbox_center(self._last_bbox)
        self.trace = [(center_x, center_y)]

        self.kf = SimpleKalmanFilter(
            dt=dt,
            process_noise=process_noise,
            measurement_noise=measurement_noise,
        )
        self.kf.set_state(center_x, center_y)

    @property
    def bbox(self):
        return self._last_bbox

    @property
    def predicted_bbox(self):
        return self._predicted_bbox

    @property
    def confirmed(self):
        return self.total_hits >= self.min_hits

    @property
    def is_dead(self):
        return self.missed_frames > self.max_missed

    def predict(self):
        predicted = self.kf.predict()
        center_x = float(predicted[0, 0])
        center_y = float(predicted[1, 0])
        self._predicted_bbox = _bbox_from_center(
            center_x,
            center_y,
            self._last_bbox[2],
            self._last_bbox[3],
        )
        self.age += 1
        return self._predicted_bbox

    def update(self, detection: Dict[str, object]):
        bbox = _as_int_bbox(detection["bbox"])
        center_x, center_y = bbox_center(bbox)
        corrected = self.kf.update((center_x, center_y))

        corrected_x = float(corrected[0, 0])
        corrected_y = float(corrected[1, 0])
        self._last_bbox = _bbox_from_center(corrected_x, corrected_y, bbox[2], bbox[3])
        self._predicted_bbox = self._last_bbox

        self.missed_frames = 0
        self.total_hits += 1
        self.hit_streak += 1

        if detection.get("lane_id") is not None:
            self.lane_id = detection["lane_id"]
        if detection.get("score") is not None:
            self.score = float(detection["score"])

        self.trace.append((corrected_x, corrected_y))
        if len(self.trace) > self.max_trace_length:
            self.trace = self.trace[-self.max_trace_length :]

        return self._last_bbox

    def mark_missed(self) -> None:
        self.missed_frames += 1
        self.hit_streak = 0

    def to_view(self):
        return TrackView(
            track_id=self.track_id,
            bbox=self.bbox,
            predicted_bbox=self.predicted_bbox,
            lane_id=self.lane_id,
            age=self.age,
            total_hits=self.total_hits,
            hit_streak=self.hit_streak,
            missed_frames=self.missed_frames,
            confirmed=self.confirmed,
            score=self.score,
            trace=list(self.trace),
        )


class MultiObjectTracker:
    """
    Minimal MOT for the traffic pipeline:
    - one Kalman filter per track
    - centroid-only prediction
    - greedy nearest-neighbor association
    - optional lane_id gating to reduce identity swaps
    """

    def __init__(
        self,
        max_center_distance: float = 90.0,
        min_hits: int = 3,
        max_missed: int = 8,
        max_trace_length: int = 30,
        dt: float = 1.0,
        process_noise: float = 1e-2,
        measurement_noise: float = 1e-1,
    ):
        self.max_center_distance = float(max_center_distance)
        self.min_hits = int(min_hits)
        self.max_missed = int(max_missed)
        self.max_trace_length = int(max_trace_length)
        self.dt = float(dt)
        self.process_noise = float(process_noise)
        self.measurement_noise = float(measurement_noise)

        self._tracks: List[SimpleTrack] = []
        self._next_track_id = 1

    def reset(self):
        self._tracks = []
        self._next_track_id = 1

    def _match_cost(self, track: SimpleTrack, detection: Dict[str, object]):
        if (
            track.lane_id is not None
            and detection.get("lane_id") is not None
            and track.lane_id != detection["lane_id"]
        ):
            return None

        predicted_center = bbox_center(track.predicted_bbox)
        detection_center = bbox_center(detection["bbox"])
        center_distance = hypot(
            predicted_center[0] - detection_center[0],
            predicted_center[1] - detection_center[1],
        )

        if center_distance > self.max_center_distance:
            return None

        return float(center_distance)

    def _associate(self, detections: List[Dict[str, object]]):
        candidate_pairs = []

        for track_index, track in enumerate(self._tracks):
            for det_index, detection in enumerate(detections):
                cost = self._match_cost(track, detection)
                if cost is None:
                    continue
                candidate_pairs.append((cost, track_index, det_index))

        candidate_pairs.sort(key=lambda item: item[0])

        matches = []
        matched_tracks = set()
        matched_detections = set()

        for _, track_index, det_index in candidate_pairs:
            if track_index in matched_tracks or det_index in matched_detections:
                continue
            matches.append((track_index, det_index))
            matched_tracks.add(track_index)
            matched_detections.add(det_index)

        unmatched_tracks = [
            track_index
            for track_index in range(len(self._tracks))
            if track_index not in matched_tracks
        ]
        unmatched_detections = [
            det_index
            for det_index in range(len(detections))
            if det_index not in matched_detections
        ]

        return matches, unmatched_tracks, unmatched_detections

    def _create_track(self, detection: Dict[str, object]):
        track = SimpleTrack(
            track_id=self._next_track_id,
            detection=detection,
            min_hits=self.min_hits,
            max_missed=self.max_missed,
            max_trace_length=self.max_trace_length,
            dt=self.dt,
            process_noise=self.process_noise,
            measurement_noise=self.measurement_noise,
        )
        self._next_track_id += 1
        return track

    def update(self, detections: Iterable[Sequence[float]]):
        normalized_detections = [_normalize_detection(det) for det in detections]

        for track in self._tracks:
            track.predict()

        matches, unmatched_tracks, unmatched_detections = self._associate(normalized_detections)

        for track_index, det_index in matches:
            self._tracks[track_index].update(normalized_detections[det_index])

        for track_index in unmatched_tracks:
            self._tracks[track_index].mark_missed()

        for det_index in unmatched_detections:
            self._tracks.append(self._create_track(normalized_detections[det_index]))

        self._tracks = [track for track in self._tracks if not track.is_dead]
        return self.get_tracks(confirmed_only=False)

    def get_tracks(self, confirmed_only: bool = True):
        tracks = self._tracks
        if confirmed_only:
            tracks = [track for track in tracks if track.confirmed]
        return [track.to_view() for track in tracks]


__all__ = [
    "MultiObjectTracker",
    "TrackView",
    "bbox_center",
    "bbox_center_bottom",
    "bbox_iou",
]
