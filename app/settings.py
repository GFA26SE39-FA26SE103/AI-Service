from __future__ import annotations

from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="AI_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    host: str = "127.0.0.1"
    port: int = 8090
    recorded_root: Path = Field(
        default_factory=lambda: (
            Path(__file__).resolve().parents[3]
            / "Backend"
            / "Back-End"
            / "src"
            / "Supermarket.Api"
            / ".local"
            / "videos"
        )
    )
    internal_service_key: SecretStr | None = None
    recorded_video_base_url: str | None = None
    model_path: str = "../yolo26s.pt"
    tracker: str = "bytetrack.yaml"
    fall_pose_model_path: str = "../yolo26s-pose.pt"
    fall_pose_interval_ms: int = Field(default=400, ge=50, le=5000)
    device: str = "cuda:0"
    half: bool = True
    confidence: float = Field(default=0.50, ge=0, le=1)
    jpeg_quality: int = Field(default=85, ge=1, le=100)
    reconnect_attempts: int = Field(default=5, ge=0)
    reconnect_delay_seconds: float = Field(default=1.0, ge=0)
    frame_timeout_seconds: float = Field(default=5.0, gt=0)
    max_frame_dimension: int = Field(default=1280, ge=320, le=3840)
    session_idle_timeout_seconds: float = Field(default=30.0, gt=0)
    max_active_camera_sessions: int = Field(default=2, ge=1, le=2)
    max_observation_gap_ms: int = Field(default=2000,gt=0)
    health_frame_max_bytes: int = Field(default=4 * 1024 * 1024, ge=1024, le=8 * 1024 * 1024)
    health_frame_max_dimension: int = Field(default=640, ge=128, le=1920)
    health_blur_variance_threshold: float = Field(default=20.0, gt=0)
    health_blocked_stddev_threshold: float = Field(default=4.0, ge=0)
    health_blocked_edge_ratio_threshold: float = Field(default=0.001, ge=0, le=1)
