from datetime import datetime, timezone
from types import SimpleNamespace
from uuid import uuid4

import numpy as np
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError
from ultralytics.engine.results import Boxes

from app.fall_detection import FallDetector, PoseEstimator, PoseResult, classify_posture, iou
from app.main import create_app
from app.monitoring_schemas import FallDetectionInput, FallObservation, MeasurementBatch, StartMonitoringRequest
from app.monitoring_tracker import MonitoringFrameTracker
from app.roi_measurements import TrackedPerson
from app.session_manager import FrameNotReadyError, SessionOwnershipError
from app.settings import Settings
from tests.test_monitoring_contract import zone

LYING_BOX = (0.40, 0.60, 0.70, 0.75)
STANDING_BOX = (0.45, 0.30, 0.55, 0.80)


def keypoints(shoulder, hip, conf=0.9):
    points = np.zeros((17, 2), dtype=np.float32)
    confidences = np.zeros(17, dtype=np.float32)
    for index in (5, 6):
        points[index] = shoulder; confidences[index] = conf
    for index in (11, 12):
        points[index] = hip; confidences[index] = conf
    return points, confidences


def test_torso_angle_decides_when_shoulders_and_hips_are_visible():
    upright = keypoints((50, 20), (50, 60))
    horizontal = keypoints((20, 50), (60, 55))
    # A wide box with an upright torso (person with arms out) is not lying.
    assert classify_posture((0, 0, 100, 60), *upright) == (False, "POSE")
    assert classify_posture((0, 0, 100, 60), *horizontal) == (True, "POSE")


def test_box_shape_is_the_fallback_when_keypoints_are_missing_or_weak():
    weak = keypoints((20, 50), (60, 55), conf=0.1)
    assert classify_posture((0, 0, 100, 60), *weak) == (True, "BOX")
    assert classify_posture((0, 0, 40, 100), None, None) == (False, "BOX")
    assert classify_posture((0, 0, 0, 100), None, None) == (False, "BOX")


def test_iou_of_identical_and_disjoint_boxes():
    assert iou(LYING_BOX, LYING_BOX) == pytest.approx(1)
    assert iou(LYING_BOX, (0, 0, 0.1, 0.1)) == 0


def person(track_id=1, box=LYING_BOX, score=0.9):
    return TrackedPerson(track_id, score, box, True)


def pose(lying=True, box=LYING_BOX):
    return PoseResult(box, lying, 0.8, "POSE")


def run(detector, zones, frames, continuity):
    """frames: list of (elapsed_ms, tracks, poses)."""
    return [detector.update(zones, tracks, poses, ms, continuity) for ms, tracks, poses in frames]


def test_a_sustained_lying_person_opens_exactly_one_episode():
    z = zone(); continuity = uuid4()
    detector = FallDetector(FallDetectionInput(sustain_seconds=5, clear_seconds=10))
    updates = run(detector, [z], [(ms, [person()], [pose()]) for ms in range(0, 8001, 1000)], continuity)
    opened = [episode for update in updates for episode, _ in update.opened]
    assert len(opened) == 1
    assert not any(update.observations for update in updates[:5])
    falling = [o for update in updates[5:] for o in update.observations]
    assert {o.episode_id for o in falling} == {opened[0]} and all(o.state == "FALLEN" for o in falling)
    assert falling[0].zone_id == z.zone_id and falling[0].started_elapsed_ms == 0 and falling[0].method == "POSE"


def test_frames_without_a_pose_pass_keep_the_episode():
    z = zone(); continuity = uuid4()
    detector = FallDetector(FallDetectionInput(sustain_seconds=1, clear_seconds=3))
    run(detector, [z], [(0, [person()], [pose()]), (1000, [person()], [pose()])], continuity)
    update = detector.update([z], [person()], None, 1200, continuity)
    assert [o.state for o in update.observations] == ["FALLEN"]


def test_standing_up_for_the_clear_time_ends_the_episode_once():
    z = zone(); continuity = uuid4()
    detector = FallDetector(FallDetectionInput(sustain_seconds=1, clear_seconds=3))
    run(detector, [z], [(0, [person()], [pose()]), (1000, [person()], [pose()])], continuity)
    stand = [person(box=STANDING_BOX)]
    updates = run(detector, [z], [(ms, stand, [pose(False, STANDING_BOX)]) for ms in (2000, 3000, 4000, 5000)], continuity)
    states = [[o.state for o in u.observations] for u in updates]
    # Last lying frame at 1000 ms + 3 s clear time = cleared at 4000 ms, reported once.
    assert states == [["FALLEN"], ["FALLEN"], ["CLEARED"], []]
    assert detector.update([z], stand, [pose(False, STANDING_BOX)], 6000, continuity).observations == []


def test_a_lost_track_ends_its_episode_after_the_clear_time():
    z = zone(); continuity = uuid4()
    detector = FallDetector(FallDetectionInput(sustain_seconds=1, clear_seconds=3))
    run(detector, [z], [(0, [person()], [pose()]), (1000, [person()], [pose()])], continuity)
    assert [o.state for o in detector.update([z], [], [], 3000, continuity).observations] == ["FALLEN"]
    assert [o.state for o in detector.update([z], [], [], 4000, continuity).observations] == ["CLEARED"]


def test_moving_while_lying_restarts_the_sustain_window():
    z = zone(); continuity = uuid4()
    detector = FallDetector(FallDetectionInput(sustain_seconds=2, clear_seconds=3))
    moved = (0.05, 0.60, 0.35, 0.75)
    updates = run(detector, [z], [(0, [person()], [pose()]), (1500, [person(box=moved)], [pose(box=moved)]),
                                  (3000, [person(box=moved)], [pose(box=moved)]), (3500, [person(box=moved)], [pose(box=moved)])], continuity)
    assert [len(u.opened) for u in updates] == [0, 0, 0, 1]


def test_a_person_outside_every_zone_or_below_confidence_opens_nothing():
    left_half = zone(roi_polygon=[dict(x=0, y=0), dict(x=0.3, y=0), dict(x=0.3, y=1), dict(x=0, y=1)])
    continuity = uuid4()
    detector = FallDetector(FallDetectionInput(sustain_seconds=1, clear_seconds=3, min_confidence=0.5))
    updates = run(detector, [left_half], [(ms, [person()], [pose()]) for ms in (0, 1000, 2000)], continuity)
    assert not any(u.opened for u in updates)
    weak = FallDetector(FallDetectionInput(sustain_seconds=1, clear_seconds=3, min_confidence=0.95))
    updates = run(weak, [zone()], [(ms, [person()], [pose()]) for ms in (0, 1000, 2000)], continuity)
    assert not any(u.opened for u in updates)


def test_a_broken_source_timeline_ends_open_episodes():
    z = zone()
    detector = FallDetector(FallDetectionInput(sustain_seconds=1, clear_seconds=3))
    run(detector, [z], [(0, [person()], [pose()]), (1000, [person()], [pose()])], uuid4())
    update = detector.update([z], [], [], 1100, uuid4())
    assert [o.state for o in update.observations] == ["CLEARED"]


def test_fall_contract_is_strict():
    z = zone()
    data = dict(zone_id=z.zone_id, config_id=z.config_id, config_version=z.config_version, episode_id=uuid4(), track_id=1,
                state="FALLEN", started_elapsed_ms=0, confidence=0.8, method="POSE", bbox=[0.1, 0.2, 0.3, 0.4])
    assert FallObservation(**data).state == "FALLEN"
    for changes in (dict(state="LYING"), dict(track_id=0), dict(bbox=[0.1, 0.2, 0.3]), dict(bbox=[0, 0, 2, 1]), dict(confidence=1.5)):
        with pytest.raises(ValidationError):
            FallObservation(**(data | changes))
    for changes in (dict(sustain_seconds=0), dict(clear_seconds=1000), dict(unknown=1)):
        with pytest.raises(ValidationError):
            FallDetectionInput(**changes)
    batch = MeasurementBatch(session_id=uuid4(), continuity_id=uuid4(), sequence=1, captured_at=datetime.now(timezone.utc),
                             source_elapsed_ms=0, configuration_fingerprint="f", zones=[])
    assert batch.falls == []


class Detector:
    def predict(self, frame, **kwargs):
        h, w = frame.shape[:2]
        box = [LYING_BOX[0] * w, LYING_BOX[1] * h, LYING_BOX[2] * w, LYING_BOX[3] * h, 0.9, 0]
        return [SimpleNamespace(boxes=Boxes(np.array([box], dtype=np.float32), (h, w)))]


class Context:
    def update(self, boxes, img=None):
        return np.array([[*b.xyxy[0], 7, float(b.conf[0]), 0, 0] for b in boxes], dtype=np.float32)


class PoseModel:
    calls = 0

    def predict(self, frame, **kwargs):
        PoseModel.calls += 1
        h, w = frame.shape[:2]
        box = np.array([[LYING_BOX[0] * w, LYING_BOX[1] * h, LYING_BOX[2] * w, LYING_BOX[3] * h]], dtype=np.float32)
        points, conf = keypoints((LYING_BOX[0] * w + 5, LYING_BOX[1] * h + 5), (LYING_BOX[2] * w - 5, LYING_BOX[3] * h - 5))
        tensor = lambda value: SimpleNamespace(cpu=lambda: SimpleNamespace(numpy=lambda: value))
        return [SimpleNamespace(boxes=SimpleNamespace(xyxy=tensor(box), conf=tensor(np.array([0.85], dtype=np.float32)), __len__=lambda: 1),
                                keypoints=SimpleNamespace(xy=tensor(points[None]), conf=tensor(conf[None])))]


def monitoring_request(fall=True):
    return StartMonitoringRequest(stream_url="http://camera.test/video", owner_id=uuid4(), configuration_fingerprint="f", zones=[zone()],
                                  fall_detection=FallDetectionInput(sustain_seconds=1, clear_seconds=3) if fall else None, device="cpu", half=False)


def test_tracker_reports_a_fall_with_one_evidence_frame_and_throttles_the_pose_pass():
    PoseModel.calls = 0
    tracker = MonitoringFrameTracker(monitoring_request(), detector=Detector(), context_factory=lambda _: Context(),
                                     pose_factory=PoseModel, pose_interval_ms=400)
    frame = np.zeros((100, 200, 3), dtype=np.uint8); continuity = uuid4()
    results = [tracker.process(frame, ms, continuity) for ms in range(0, 1501, 100)]
    assert PoseModel.calls == 4  # 0, 400, 800, 1200 ms
    evidence = [r.fall_evidence for r in results if r.fall_evidence]
    assert len(evidence) == 1 and list(evidence[0].values())[0][:2] == b"\xff\xd8"
    episode = list(evidence[0])[0]
    assert {o.episode_id for r in results for o in r.falls} == {episode}
    assert results[-1].measurements[0].people_count == 1


def test_tracker_without_fall_detection_never_loads_the_pose_model():
    def fail():
        raise AssertionError("pose model must not load")
    tracker = MonitoringFrameTracker(monitoring_request(fall=False), detector=Detector(), context_factory=lambda _: Context(), pose_factory=fail)
    result = tracker.process(np.zeros((100, 200, 3), dtype=np.uint8), 0, uuid4())
    assert result.falls == [] and result.fall_evidence == {}


def test_pose_estimator_skips_invalid_boxes():
    class Empty:
        def predict(self, frame, **kwargs):
            return [SimpleNamespace(boxes=None, keypoints=None)]
    assert PoseEstimator(Empty(), device="cpu", half=False, confidence=0.5).estimate(np.zeros((10, 10, 3), dtype=np.uint8)) == []
    estimate = PoseEstimator(PoseModel(), device="cpu", half=False, confidence=0.5).estimate(np.zeros((100, 200, 3), dtype=np.uint8))
    assert len(estimate) == 1 and estimate[0].lying and estimate[0].method == "POSE"


def test_evidence_route_requires_owner_and_known_episode():
    camera, owner, episode = uuid4(), uuid4(), uuid4()

    class Manager:
        async def fall_evidence(self, camera_id, owner_id, episode_id):
            if owner_id != owner:
                raise SessionOwnershipError("AI_SESSION_OWNER_MISMATCH")
            if episode_id != episode:
                raise FrameNotReadyError("AI_FALL_EVIDENCE_NOT_FOUND")
            return b"\xff\xd8jpeg"

    with TestClient(create_app(Settings(internal_service_key="k"), Manager())) as client:
        url = f"/monitoring/sessions/{camera}/falls/{episode}/evidence"
        headers = {"X-AI-Service-Key": "k", "X-AI-Monitoring-Owner": str(owner)}
        assert client.get(url, headers={"X-AI-Monitoring-Owner": str(owner)}).status_code == 401
        ok = client.get(url, headers=headers)
        assert ok.status_code == 200 and ok.headers["content-type"] == "image/jpeg" and ok.content == b"\xff\xd8jpeg"
        assert client.get(url, headers=headers | {"X-AI-Monitoring-Owner": str(uuid4())}).status_code == 409
        missing = client.get(f"/monitoring/sessions/{camera}/falls/{uuid4()}/evidence", headers=headers)
        assert missing.status_code == 404 and missing.json()["code"] == "AI_FALL_EVIDENCE_NOT_FOUND"


def test_switching_fall_detection_off_releases_the_pose_model_and_on_loads_it_again():
    loads = []

    def factory():
        loads.append(1)
        return PoseModel()
    tracker = MonitoringFrameTracker(monitoring_request(), detector=Detector(), context_factory=lambda _: Context(), pose_factory=factory)
    off = monitoring_request(fall=False)
    tracker.reconfigure(off)
    assert tracker._pose is None and tracker._falls is None
    tracker.reconfigure(monitoring_request())
    assert len(loads) == 2 and tracker._pose is not None
