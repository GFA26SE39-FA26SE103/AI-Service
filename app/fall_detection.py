"""Fallen-person detection (SRS BR-49–BR-53).

A pose pass classifies each tracked person as lying or upright. A person who stays lying and
almost still for the configured sustain time opens one fall episode; the episode ends after the
person has been upright (or out of view) for the configured clear time. Repeated frames of the
same episode never open another one, so the backend can deduplicate on ``episode_id``.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from uuid import UUID, uuid4

import numpy as np

from app.monitoring_schemas import FallDetectionInput, FallObservation, MonitoringZoneInput
from app.roi_measurements import TrackedPerson, _contains_person_anchor

# COCO keypoint indexes used for the torso direction.
LEFT_SHOULDER, RIGHT_SHOULDER, LEFT_HIP, RIGHT_HIP = 5, 6, 11, 12


@dataclass(frozen=True)
class PoseResult:
    """One pose detection in normalized frame coordinates."""
    bbox: tuple[float, float, float, float]
    lying: bool
    score: float
    method: str  # "POSE" when the torso angle decided, "BOX" when the box shape decided


def classify_posture(bbox_px: tuple[float, float, float, float], keypoints: np.ndarray | None,
                     keypoint_conf: np.ndarray | None, *, min_keypoint_conf: float = 0.35,
                     torso_angle_deg: float = 60.0, aspect_ratio: float = 1.3) -> tuple[bool, str]:
    """Returns (lying, method). Keypoints are pixel (x, y) rows; the torso decides when visible."""
    left, top, right, bottom = bbox_px
    width, height = right - left, bottom - top
    if width <= 0 or height <= 0:
        return False, "BOX"
    if keypoints is not None and keypoint_conf is not None and len(keypoints) > RIGHT_HIP:
        def mid(a: int, b: int) -> tuple[float, float] | None:
            points = [keypoints[i] for i in (a, b) if keypoint_conf[i] >= min_keypoint_conf]
            if not points:
                return None
            return float(np.mean([p[0] for p in points])), float(np.mean([p[1] for p in points]))
        shoulders, hips = mid(LEFT_SHOULDER, RIGHT_SHOULDER), mid(LEFT_HIP, RIGHT_HIP)
        if shoulders is not None and hips is not None:
            dx, dy = hips[0] - shoulders[0], hips[1] - shoulders[1]
            # A torso shorter than a tenth of the box is too unreliable to judge an angle.
            if math.hypot(dx, dy) >= 0.1 * max(width, height):
                angle = math.degrees(math.atan2(abs(dx), abs(dy)))  # 0 = upright, 90 = horizontal
                return angle >= torso_angle_deg, "POSE"
    return width / height >= aspect_ratio, "BOX"


def iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    left, top = max(a[0], b[0]), max(a[1], b[1])
    right, bottom = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, right - left) * max(0.0, bottom - top)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


@dataclass
class _Episode:
    episode_id: UUID
    zone: MonitoringZoneInput
    started_ms: int
    confidence: float
    method: str
    bbox: tuple[float, float, float, float]


@dataclass
class _TrackState:
    last_seen_ms: int
    candidate_since_ms: int | None = None
    candidate_center: tuple[float, float] | None = None
    last_lying_ms: int | None = None
    episode: _Episode | None = None


@dataclass
class FallUpdate:
    observations: list[FallObservation] = field(default_factory=list)
    opened: list[tuple[UUID, tuple[float, float, float, float]]] = field(default_factory=list)
    fallen_boxes: list[tuple[float, float, float, float]] = field(default_factory=list)


class FallDetector:
    """Per-track fall state machine. Times are source-elapsed milliseconds."""

    def __init__(self, config: FallDetectionInput, *, iou_min: float = 0.3, max_motion: float = 0.5) -> None:
        self._config = config
        self._iou_min = iou_min
        self._max_motion = max_motion
        self._tracks: dict[int, _TrackState] = {}
        self._continuity: UUID | None = None
        self._last_ms: int | None = None

    @property
    def config(self) -> FallDetectionInput:
        return self._config

    def reset(self) -> None:
        self._tracks.clear()
        self._continuity = None
        self._last_ms = None

    def update(self, zones: list[MonitoringZoneInput], tracks: list[TrackedPerson], poses: list[PoseResult] | None,
               elapsed_ms: int, continuity_id: UUID) -> FallUpdate:
        """``poses`` is None on frames without a pose pass; only lost-track timing advances then."""
        if self._continuity != continuity_id or (self._last_ms is not None and elapsed_ms < self._last_ms):
            # A broken source timeline cannot prove a continuous fall; open episodes end with it.
            closed = self._close_all(elapsed_ms)
            self.reset()
            self._continuity, self._last_ms = continuity_id, elapsed_ms
            result = self._step(zones, tracks, poses, elapsed_ms)
            result.observations[:0] = closed
            return result
        self._continuity, self._last_ms = continuity_id, elapsed_ms
        return self._step(zones, tracks, poses, elapsed_ms)

    def _step(self, zones: list[MonitoringZoneInput], tracks: list[TrackedPerson], poses: list[PoseResult] | None,
              elapsed_ms: int) -> FallUpdate:
        sustain_ms = round(self._config.sustain_seconds * 1000)
        clear_ms = round(self._config.clear_seconds * 1000)
        result = FallUpdate()
        valid = [t for t in tracks if t.observed and t.track_id > 0 and math.isfinite(t.score)
                 and t.score >= self._config.min_confidence]
        for track in valid:
            state = self._tracks.setdefault(track.track_id, _TrackState(last_seen_ms=elapsed_ms))
            state.last_seen_ms = elapsed_ms
            if poses is None:
                continue
            pose = max(poses, key=lambda p: iou(p.bbox, track.bbox), default=None)
            matched = pose is not None and iou(pose.bbox, track.bbox) >= self._iou_min
            center = ((track.bbox[0] + track.bbox[2]) / 2, (track.bbox[1] + track.bbox[3]) / 2)
            if matched and pose.lying:
                state.last_lying_ms = elapsed_ms
                if state.episode is not None:
                    state.episode.bbox = track.bbox
                    continue
                size = max(track.bbox[2] - track.bbox[0], track.bbox[3] - track.bbox[1])
                moved = state.candidate_center is not None and math.dist(center, state.candidate_center) > self._max_motion * size
                if state.candidate_since_ms is None or moved:
                    state.candidate_since_ms, state.candidate_center = elapsed_ms, center
                if elapsed_ms - state.candidate_since_ms >= sustain_ms:
                    zone = next((z for z in zones if any(_contains_person_anchor(roi, track.bbox, use_box_center=True)
                                                         for roi in [z.roi_polygon, *z.additional_roi_polygons])), None)
                    if zone is not None:
                        state.episode = _Episode(uuid4(), zone, state.candidate_since_ms, pose.score if pose.score > 0 else track.score,
                                                 pose.method, track.bbox)
                        result.opened.append((state.episode.episode_id, track.bbox))
            else:
                if state.episode is None:
                    state.candidate_since_ms = state.candidate_center = None
                elif state.last_lying_ms is not None and elapsed_ms - state.last_lying_ms >= clear_ms:
                    result.observations.append(self._observation(state.episode, track.track_id, "CLEARED"))
                    state.episode = None
                    state.candidate_since_ms = state.candidate_center = None
        for track_id, state in list(self._tracks.items()):
            if elapsed_ms - state.last_seen_ms < clear_ms:
                continue
            # The person left the view (helped up or moved away); a lost track closes its episode.
            if state.episode is not None:
                result.observations.append(self._observation(state.episode, track_id, "CLEARED"))
            del self._tracks[track_id]
        for track_id, state in self._tracks.items():
            if state.episode is not None:
                result.observations.append(self._observation(state.episode, track_id, "FALLEN"))
                result.fallen_boxes.append(state.episode.bbox)
        return result

    def _close_all(self, elapsed_ms: int) -> list[FallObservation]:
        return [self._observation(s.episode, track_id, "CLEARED") for track_id, s in self._tracks.items() if s.episode is not None]

    @staticmethod
    def _observation(episode: _Episode, track_id: int, state: str) -> FallObservation:
        return FallObservation(zone_id=episode.zone.zone_id, config_id=episode.zone.config_id, config_version=episode.zone.config_version,
                               episode_id=episode.episode_id, track_id=track_id, state=state, started_elapsed_ms=episode.started_ms,
                               confidence=min(1.0, max(0.0, episode.confidence)), method=episode.method,
                               bbox=[min(1.0, max(0.0, v)) for v in episode.bbox])


class PoseEstimator:
    """Runs a YOLO pose model and classifies posture for each detected person."""

    def __init__(self, model, *, device: str, half: bool, confidence: float) -> None:
        self._model = model
        self._device, self._half, self._confidence = device, half, confidence

    def estimate(self, frame: np.ndarray) -> list[PoseResult]:
        height, width = frame.shape[:2]
        results = self._model.predict(frame, classes=[0], conf=self._confidence, device=self._device, half=self._half, verbose=False)
        result = results[0]
        if result.boxes is None:
            return []
        boxes = result.boxes.xyxy.cpu().numpy()
        if len(boxes) == 0:
            return []
        scores = result.boxes.conf.cpu().numpy()
        keypoints = result.keypoints.xy.cpu().numpy() if result.keypoints is not None else None
        keypoint_conf = result.keypoints.conf.cpu().numpy() if result.keypoints is not None and result.keypoints.conf is not None else None
        poses = []
        for index, box in enumerate(boxes):
            if not np.isfinite(box).all() or box[2] <= box[0] or box[3] <= box[1]:
                continue
            lying, method = classify_posture(tuple(float(v) for v in box),
                                             keypoints[index] if keypoints is not None else None,
                                             keypoint_conf[index] if keypoint_conf is not None else None)
            poses.append(PoseResult((float(box[0]) / width, float(box[1]) / height, float(box[2]) / width, float(box[3]) / height),
                                    lying, float(scores[index]), method))
        return poses
