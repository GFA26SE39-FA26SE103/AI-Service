import asyncio
from types import SimpleNamespace
from uuid import uuid4
import pytest
from app.monitoring_schemas import StartMonitoringRequest, ZoneMeasurement
from app.schemas import SessionState
from app.session_manager import FrameNotReadyError, SessionManager, SessionOwnershipError
from tests.fakes import FakeTracker, RecordingFactories, frame
from tests.test_monitoring_contract import zone


class EventTracker(FakeTracker):
    def __init__(self, request):
        super().__init__()
        self.zones = request.zones

    def process(self, value, elapsed_ms, continuity_id):
        return SimpleNamespace(annotated_frame=value, annotation_context="confidence:0.5", checkouts=[], falls=[],
            measurements=[ZoneMeasurement(zone_id=z.zone_id, config_id=z.config_id, config_version=z.config_version,
                people_count=1, queue_count=0) for z in self.zones])

    def reset_tracking(self):
        pass


async def completed(manager, camera):
    async with asyncio.timeout(3):
        while manager.status_now(camera).state not in (SessionState.COMPLETED, SessionState.ERROR):
            await asyncio.sleep(.01)
    assert manager.status_now(camera).state == SessionState.COMPLETED


def setup(values):
    factories = RecordingFactories.with_sequences([(True, frame(v)) for v in values] + [(False, None)])
    def reader(body):
        value = factories.reader_factory(body)
        value.fps = 25; value.frame_interval = .001; value.position_ms = None
        return value
    manager = SessionManager(reader, factories.tracker_factory, monitoring_tracker_factory=EventTracker)
    body = StartMonitoringRequest(stream_url="http://camera.test/video", source_type="RECORDED",
        owner_id=uuid4(), configuration_fingerprint="event-evidence-test", zones=[zone()])
    return manager, body, uuid4()


@pytest.mark.asyncio
async def test_evidence_returns_exact_measurement_frame_and_checks_session_and_owner():
    manager, body, camera = setup([1, 2])
    try:
        await manager.start_monitoring(camera, body)
        await completed(manager, camera)
        session = manager.status_now(camera).session_id
        assert await manager.event_evidence(camera, body.owner_id, session, 1) == b"jpeg:1"
        assert await manager.event_evidence(camera, body.owner_id, session, 2) == b"jpeg:2"
        with pytest.raises(FrameNotReadyError):
            await manager.event_evidence(camera, body.owner_id, uuid4(), 1)
        with pytest.raises(FrameNotReadyError):
            await manager.event_evidence(camera, body.owner_id, session, 99)
        with pytest.raises(SessionOwnershipError):
            await manager.event_evidence(camera, uuid4(), session, 1)
        await manager.stop_monitoring(camera, body.owner_id)
        assert not manager._sessions[camera].event_frames
        assert manager._sessions[camera].event_frame_bytes == 0
    finally:
        await manager.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("frames,bytes_limit", [(2, 1000), (128, 12)])
async def test_event_frame_buffer_limits_both_count_and_bytes(monkeypatch, frames, bytes_limit):
    monkeypatch.setattr("app.session_manager.MAX_EVENT_FRAMES", frames)
    monkeypatch.setattr("app.session_manager.MAX_EVENT_FRAME_BYTES", bytes_limit)
    manager, body, camera = setup([1, 2, 3, 4])
    try:
        await manager.start_monitoring(camera, body)
        await completed(manager, camera)
        session = manager.status_now(camera).session_id
        with pytest.raises(FrameNotReadyError):
            await manager.event_evidence(camera, body.owner_id, session, 1)
        assert await manager.event_evidence(camera, body.owner_id, session, 4) == b"jpeg:4"
        assert len(manager._sessions[camera].event_frames) <= frames
        assert manager._sessions[camera].event_frame_bytes <= bytes_limit
    finally:
        await manager.shutdown()
