from dataclasses import dataclass, field
from types import SimpleNamespace
from uuid import UUID
import math
import cv2
import numpy as np
from ultralytics import YOLO
from ultralytics.trackers.byte_tracker import BYTETracker
from ultralytics.utils import YAML
from ultralytics.utils.checks import check_yaml
from app.fall_detection import FallDetector,PoseEstimator
from app.monitoring_schemas import CheckoutMeasurement,FallObservation,StartMonitoringRequest,ZoneMeasurement
from app.roi_measurements import CheckoutRoiMeasurements,RoiMeasurements,TrackedPerson

@dataclass
class MonitoringFrameResult:
    annotated_frame: np.ndarray
    measurements: list[ZoneMeasurement]
    annotation_context: str
    checkouts: list[CheckoutMeasurement]=field(default_factory=list)
    falls: list[FallObservation]=field(default_factory=list)
    fall_evidence: dict[UUID,bytes]=field(default_factory=dict)

class MonitoringFrameTracker:
    def __init__(self,request: StartMonitoringRequest,jpeg_quality: int=85,max_frame_dimension: int=1280,*,detector=None,context_factory=None,
                 pose_factory=None,pose_interval_ms: int=400):
        self._request=request
        # The pose model loads only when fall detection is enabled, so people counting is unaffected otherwise.
        self._pose_factory=pose_factory; self._pose_interval_ms=pose_interval_ms
        self._pose: PoseEstimator|None=None; self._falls: FallDetector|None=None; self._last_pose_ms: int|None=None
        self._model=detector if detector is not None else YOLO(request.model)
        self._jpeg_quality=jpeg_quality; self._max_frame_dimension=max_frame_dimension
        self._context_factory=context_factory or BYTETracker
        self._args=SimpleNamespace(**YAML.load(check_yaml(request.tracker)))
        if self._args.tracker_type!="bytetrack": raise ValueError("AI_TRACKER_UNSUPPORTED")
        self.reconfigure(request)

    def reconfigure(self,request: StartMonitoringRequest):
        self._request=request
        self._zones=request.zones
        self._checkout_mappings=request.checkout_mappings
        confidences={z.confidence for z in self._zones}|{m.confidence for m in self._checkout_mappings}
        self._contexts={confidence:self._context_factory(self._args) for confidence in sorted(confidences)}
        self._measurements=RoiMeasurements()
        self._checkout_measurements=CheckoutRoiMeasurements()
        fall=request.fall_detection
        # Switched off: drop the pose model too, so it uses no GPU memory or time until switched on again.
        if fall is None: self._falls=None; self._pose=None
        else:
            if self._pose is None:
                if self._pose_factory is None: raise ValueError("AI_FALL_DETECTION_UNAVAILABLE")
                self._pose=PoseEstimator(self._pose_factory(),device=request.device,half=request.half,confidence=fall.min_confidence)
            if self._falls is None or self._falls.config!=fall: self._falls=FallDetector(fall)
            else: self._falls.reset()
        self._last_pose_ms=None

    def reset_tracking(self): self.reconfigure(self._request)

    def process(self,frame: np.ndarray,elapsed_ms: int,continuity_id: UUID) -> MonitoringFrameResult:
        height,width=frame.shape[:2]
        if max(height,width)>self._max_frame_dimension:
            scale=self._max_frame_dimension/max(height,width)
            frame=cv2.resize(frame,(round(width*scale),round(height*scale)),interpolation=cv2.INTER_AREA)
            height,width=frame.shape[:2]
        results=self._model.predict(frame,classes=[0],conf=min(self._contexts),device=self._request.device,half=self._request.half,verbose=False)
        boxes=results[0].boxes.cpu().numpy()
        # Drop invalid boxes before tracker association, not just before counting.
        data=boxes.data
        valid=np.isfinite(data).all(axis=1)&(data[:,2]>data[:,0])&(data[:,3]>data[:,1])&(data[:,4]>=0)&(data[:,4]<=1)&(data[:,5]==0)
        boxes=boxes[valid]
        tracks_by_conf={}
        for confidence,context in self._contexts.items():
            filtered=boxes[boxes.conf>=confidence]
            tracked=context.update(filtered,frame)
            tracks=[]
            for row in tracked:
                if len(row)<8 or not all(math.isfinite(float(x)) for x in row): continue
                # BYTETracker returns confirmed tracks updated by current detections.
                if int(row[6])!=0 or row[4]<=0 or int(row[4])!=row[4]: continue
                tracks.append(TrackedPerson(int(row[4]),float(row[5]),(float(row[0])/width,float(row[1])/height,float(row[2])/width,float(row[3])/height),True))
            tracks_by_conf[confidence]=tracks
        measurements=[self._measurements.observe(zone,tracks_by_conf[zone.confidence],elapsed_ms,continuity_id) for zone in self._zones]
        checkouts=[self._checkout_measurements.observe(mapping,tracks_by_conf[mapping.confidence],elapsed_ms,continuity_id)
                   for mapping in self._checkout_mappings]
        fall_update=None
        if self._falls is not None and self._pose is not None:
            run_pose=self._last_pose_ms is None or elapsed_ms<self._last_pose_ms or elapsed_ms-self._last_pose_ms>=self._pose_interval_ms
            poses=self._pose.estimate(frame) if run_pose else None
            if run_pose: self._last_pose_ms=elapsed_ms
            tracks=tracks_by_conf.get(min(self._contexts),[])
            fall_update=self._falls.update(self._zones,tracks,poses,elapsed_ms,continuity_id)
        lowest=min(self._contexts); label=f"confidence:{lowest:g}"
        annotated=frame.copy()
        for track in tracks_by_conf[lowest]:
            x1,y1,x2,y2=track.bbox
            left,top,right,bottom=round(x1*width),round(y1*height),round(x2*width),round(y2*height)
            cv2.rectangle(annotated,(left,top),(right,bottom),(255,0,0),2)
            cv2.putText(annotated,f"id:{track.track_id} person {track.score:.2f}",(left,max(12,top-5)),cv2.FONT_HERSHEY_SIMPLEX,.4,(255,0,0),1)
        cv2.putText(annotated,label,(8,22),cv2.FONT_HERSHEY_SIMPLEX,.5,(255,255,255),1)
        if fall_update is None: return MonitoringFrameResult(annotated,measurements,label,checkouts)
        for box in fall_update.fallen_boxes: self._draw_fallen(annotated,box)
        evidence={}
        for episode_id,box in fall_update.opened:
            snapshot=annotated.copy(); self._draw_fallen(snapshot,box)
            evidence[episode_id]=self.encode_jpeg(snapshot)
        return MonitoringFrameResult(annotated,measurements,label,checkouts,fall_update.observations,evidence)

    @staticmethod
    def _draw_fallen(image: np.ndarray,box: tuple[float,float,float,float]):
        height,width=image.shape[:2]
        left,top,right,bottom=round(box[0]*width),round(box[1]*height),round(box[2]*width),round(box[3]*height)
        cv2.rectangle(image,(left,top),(right,bottom),(0,0,255),3)
        cv2.putText(image,"FALLEN",(left,max(14,top-6)),cv2.FONT_HERSHEY_SIMPLEX,.6,(0,0,255),2)

    def encode_jpeg(self,frame: np.ndarray) -> bytes:
        ok,encoded=cv2.imencode(".jpg",frame,[int(cv2.IMWRITE_JPEG_QUALITY),self._jpeg_quality])
        if not ok: raise RuntimeError("AI_FRAME_ENCODE_FAILED")
        return encoded.tobytes()
