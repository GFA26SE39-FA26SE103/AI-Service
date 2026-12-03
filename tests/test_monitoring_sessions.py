import asyncio
from uuid import uuid4
import pytest
from app.monitoring_schemas import StartMonitoringRequest,ZoneMeasurement
from app.monitoring_tracker import MonitoringFrameResult
from app.session_manager import SessionCapacityError,SessionManager,SessionOwnershipError
from app.schemas import StartSessionRequest,SessionState
from tests.fakes import RecordingFactories,FakeTracker,frame
from tests.test_monitoring_contract import zone

class MonitoringFake(FakeTracker):
    def __init__(self,request): super().__init__(); self.zones=request.zones
    def process(self,value,elapsed_ms,continuity_id):
        return MonitoringFrameResult(value,[ZoneMeasurement(zone_id=z.zone_id,config_id=z.config_id,config_version=z.config_version,people_count=1,queue_count=0) for z in self.zones],"confidence:0.5")
    def reconfigure(self,request): self.zones=request.zones
    def reset_tracking(self): pass

def request(**changes):
    return StartMonitoringRequest(**(dict(stream_url="http://camera.test/video",owner_id=uuid4(),configuration_fingerprint="one",zones=[zone()])|changes))

async def wait_for_frames(manager,camera,count=1):
    async with asyncio.timeout(3):
        while manager.status_now(camera).frame_sequence<count: await asyncio.sleep(.01)

@pytest.mark.asyncio
async def test_monitoring_preview_attaches_and_viewer_release_cannot_stop_owner():
    factories=RecordingFactories.with_sequences([(True,frame(1))]); made=[]
    def create(body): made.append(MonitoringFake(body)); return made[-1]
    manager=SessionManager(factories.reader_factory,factories.tracker_factory,monitoring_tracker_factory=create)
    camera=uuid4(); body=request()
    await manager.start_monitoring(camera,body); await wait_for_frames(manager,camera)
    before=manager.status_now(camera).session_id
    attached=await manager.start(camera,StartSessionRequest(stream_url="http://camera.test/video"))
    assert attached.purpose=="MONITORING" and attached.session_id==before and attached.viewer_lease_id is not None and len(made)==1
    released=await manager.release_viewer(camera,attached.viewer_lease_id)
    assert released.purpose=="MONITORING" and manager.active_worker_count==1
    with pytest.raises(SessionOwnershipError,match="AI_SESSION_OWNER_MISMATCH"): await manager.measurements(camera,uuid4(),None,0,64)
    page=await manager.measurements(camera,body.owner_id,None,0,64)
    assert page.batches[0].zones[0].people_count==1
    assert str(body.owner_id) not in manager.status_now(camera).model_dump_json()
    await manager.stop_monitoring(camera,body.owner_id)
    assert manager.status_now(camera).state==SessionState.STOPPED

@pytest.mark.asyncio
async def test_completed_session_not_replayed_and_reconfigure_does_not_reopen_source():
    factories=RecordingFactories.with_sequences([(True,frame(1)),(True,frame(2)),(False,None)])
    def reader(body):
        r=factories.reader_factory(body); r.fps=10; r.frame_interval=.1; r.position_ms=None; return r
    manager=SessionManager(reader,factories.tracker_factory,monitoring_tracker_factory=MonitoringFake)
    camera=uuid4(); body=request(source_type="RECORDED")
    await manager.start_monitoring(camera,body); await wait_for_frames(manager,camera)
    second=body.model_copy(update=dict(configuration_fingerprint="two",zones=[body.zones[0],zone()]))
    await manager.start_monitoring(camera,second)
    async with asyncio.timeout(3):
        while manager.status_now(camera).state not in (SessionState.COMPLETED,SessionState.ERROR): await asyncio.sleep(.01)
    assert manager.status_now(camera).state==SessionState.COMPLETED
    assert len(factories.readers)==1 and manager.status_now(camera).frame_sequence==2
    await manager.start(camera,StartSessionRequest(stream_url=body.stream_url))
    assert len(factories.readers)==1
    page=await manager.measurements(camera,body.owner_id,None,0,64)
    assert page.batches[-1].configuration_fingerprint=="two" and len(page.batches[-1].zones)==2
    assert page.batches[-1].sequence==2
    assert (await manager.measurements(camera,body.owner_id,page.session_id,2,64)).batches==[]
    await manager.stop_monitoring(camera,body.owner_id)

@pytest.mark.asyncio
async def test_viewer_polling_does_not_renew_monitoring_owner_lease():
    factories=RecordingFactories.with_sequences([(True,frame(1))])
    manager=SessionManager(factories.reader_factory,factories.tracker_factory,monitoring_tracker_factory=MonitoringFake,session_idle_timeout_seconds=.08)
    camera=uuid4(); body=request(); await manager.start_monitoring(camera,body)
    viewer=await manager.start(camera,StartSessionRequest(stream_url=body.stream_url))
    async with asyncio.timeout(3):
        while manager.status_now(camera).state!=SessionState.STOPPED:
            try: await manager.status(camera,viewer.viewer_lease_id)
            except RuntimeError: pass
            await asyncio.sleep(.01)
    assert manager.active_worker_count==0

@pytest.mark.asyncio
async def test_reconfigure_at_eof_updates_version_without_replaying_or_serving_old_measurements():
    factories=RecordingFactories.with_sequences([(True,frame(1)),(False,None)])
    def reader(body):
        r=factories.reader_factory(body); r.fps=10; r.frame_interval=.01; r.position_ms=None; return r
    manager=SessionManager(reader,factories.tracker_factory,monitoring_tracker_factory=MonitoringFake)
    camera=uuid4(); body=request(source_type="RECORDED")
    await manager.start_monitoring(camera,body)
    async with asyncio.timeout(3):
        while manager.status_now(camera).state!=SessionState.COMPLETED: await asyncio.sleep(.01)
    second=body.model_copy(update=dict(configuration_fingerprint="new-at-eof",zones=[zone()]))
    status=await manager.start_monitoring(camera,second)
    assert status.state==SessionState.COMPLETED and status.configuration_fingerprint=="new-at-eof"
    assert status.annotation_context is None
    assert len(factories.readers)==1
    page=await manager.measurements(camera,body.owner_id,None,0,64)
    assert not page.batches
    await manager.stop_monitoring(camera,body.owner_id)

@pytest.mark.asyncio
async def test_reconnect_keeps_order_but_resets_tracking_continuity():
    factories=RecordingFactories.with_sequences([(True,frame(1)),(False,None)],[(True,frame(2))])
    made=[]
    class ResetRecording(MonitoringFake):
        resets=0
        def reset_tracking(self): self.resets+=1
    def tracker(body):
        item=ResetRecording(body); made.append(item); return item
    manager=SessionManager(factories.reader_factory,factories.tracker_factory,monitoring_tracker_factory=tracker,reconnect_delay_seconds=0)
    camera=uuid4(); body=request()
    try:
        await manager.start_monitoring(camera,body); await wait_for_frames(manager,camera,2)
        page=await manager.measurements(camera,body.owner_id,None,0,64)
        assert [b.sequence for b in page.batches[:2]]==[1,2]
        assert page.batches[0].continuity_id!=page.batches[1].continuity_id
        assert page.batches[1].source_elapsed_ms>=page.batches[0].source_elapsed_ms
        assert made[0].resets>=1 and len(factories.readers)==2
    finally:
        await manager.shutdown()


@pytest.mark.asyncio
async def test_disconnect_emits_no_synthetic_zero_measurement():
    factories=RecordingFactories.with_sequences([(True,frame(3)),(False,None)])

    class NonZeroMonitoringFake(MonitoringFake):
        def process(self,value,elapsed_ms,continuity_id):
            return MonitoringFrameResult(value,[ZoneMeasurement(zone_id=z.zone_id,config_id=z.config_id,config_version=z.config_version,people_count=4,queue_count=3) for z in self.zones],"confidence:0.5")

    manager=SessionManager(
        factories.reader_factory,
        factories.tracker_factory,
        monitoring_tracker_factory=NonZeroMonitoringFake,
        reconnect_delay_seconds=.5,
    )
    camera=uuid4(); body=request()
    try:
        await manager.start_monitoring(camera,body)
        async with asyncio.timeout(3):
            while manager.status_now(camera).state!=SessionState.RECONNECTING:
                await asyncio.sleep(.01)

        page=await manager.measurements(camera,body.owner_id,None,0,64)

        assert len(page.batches)==1
        assert page.batches[0].zones[0].people_count==4
        assert page.batches[0].zones[0].queue_count==3
        assert all(
            zone.people_count!=0 or zone.queue_count!=0
            for batch in page.batches
            for zone in batch.zones
        )
    finally:
        await manager.shutdown()


@pytest.mark.asyncio
async def test_preview_and_monitoring_workers_share_same_two_camera_capacity():
    factories=RecordingFactories.with_sequences([(True,frame(51))],[(True,frame(52))],[(True,frame(53))])
    manager=SessionManager(
        factories.reader_factory,
        factories.tracker_factory,
        monitoring_tracker_factory=MonitoringFake,
        max_active_camera_sessions=2,
    )
    preview_camera,monitoring_camera,third_camera=uuid4(),uuid4(),uuid4()
    try:
        await manager.start(preview_camera,StartSessionRequest(stream_url="http://camera.test/preview"))
        await manager.start_monitoring(monitoring_camera,request(stream_url="http://camera.test/monitoring"))
        async with asyncio.timeout(3):
            while manager.active_worker_count<2: await asyncio.sleep(.01)

        with pytest.raises(SessionCapacityError,match="AI_SESSION_CAPACITY"):
            await manager.start(third_camera,StartSessionRequest(stream_url="http://camera.test/third"))

        assert manager.active_worker_count==2
    finally:
        await manager.shutdown()


@pytest.mark.asyncio
async def test_viewer_release_never_stops_monitoring_owner():
    factories=RecordingFactories.with_sequences([(True,frame(54))])
    manager=SessionManager(factories.reader_factory,factories.tracker_factory,monitoring_tracker_factory=MonitoringFake)
    camera=uuid4(); body=request()
    try:
        await manager.start_monitoring(camera,body); await wait_for_frames(manager,camera)
        first=await manager.start(camera,StartSessionRequest(stream_url=body.stream_url))
        second=await manager.start(camera,StartSessionRequest(stream_url=body.stream_url))

        await manager.release_viewer(camera,first.viewer_lease_id)
        await manager.release_viewer(camera,second.viewer_lease_id)

        assert manager.status_now(camera).purpose=="MONITORING"
        assert manager.status_now(camera).state==SessionState.LIVE
        assert manager.active_worker_count==1
    finally:
        await manager.shutdown()


@pytest.mark.asyncio
async def test_monitoring_replacement_invalidates_preview_generation_leases():
    factories=RecordingFactories.with_sequences([(True,frame(55))],[(True,frame(56))])
    manager=SessionManager(factories.reader_factory,factories.tracker_factory,monitoring_tracker_factory=MonitoringFake)
    camera=uuid4(); body=request()
    preview=await manager.start(camera,StartSessionRequest(stream_url=body.stream_url))
    await wait_for_frames(manager,camera)

    monitoring=await manager.start_monitoring(camera,body)
    attached=await manager.start(camera,StartSessionRequest(stream_url=body.stream_url))

    with pytest.raises(RuntimeError,match="AI_VIEWER_LEASE_EXPIRED"):
        await manager.status(camera,preview.viewer_lease_id)
    assert attached.viewer_lease_id is not None
    assert attached.session_id==monitoring.session_id
    assert attached.session_id!=preview.session_id
    await manager.shutdown()

@pytest.mark.asyncio
async def test_switching_fall_detection_reconfigures_the_running_session_with_the_same_fingerprint():
    from app.monitoring_schemas import FallDetectionInput
    factories=RecordingFactories.with_sequences([(True,frame(1))]); made=[]; applied=[]
    class Fake(MonitoringFake):
        def reconfigure(self,request): applied.append(request.fall_detection); super().reconfigure(request)
    def create(body): made.append(Fake(body)); return made[-1]
    manager=SessionManager(factories.reader_factory,factories.tracker_factory,monitoring_tracker_factory=create)
    camera=uuid4(); body=request()
    await manager.start_monitoring(camera,body); await wait_for_frames(manager,camera)
    await manager.start_monitoring(camera,body.model_copy(update=dict(fall_detection=FallDetectionInput())))
    async with asyncio.timeout(3):
        while not applied: await asyncio.sleep(.01)
    assert applied==[FallDetectionInput()] and len(made)==1 and len(factories.readers)==1
    await manager.stop_monitoring(camera,body.owner_id)
