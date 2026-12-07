"""Smart Scan settings (read from backend/.env). Kept separate from app/config.py, which is foundation-owned."""

from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from ..config import BACKEND_DIR, get_settings

MB = 1024 * 1024


class ScanSettings(BaseSettings):
    model_config = SettingsConfigDict(env_file=BACKEND_DIR / ".env", env_file_encoding="utf-8", extra="ignore")

    # Path to the COLMAP executable (colmap / colmap.exe / COLMAP.bat). Empty → looked up on PATH.
    colmap_path: str = ""
    # Use CUDA SIFT extraction/matching (requires a CUDA build of COLMAP and an NVIDIA GPU).
    colmap_use_gpu: bool = False
    # Run dense reconstruction (needs CUDA). Sparse is used when dense is off or fails.
    colmap_dense: bool = False
    colmap_timeout_s: int = Field(default=3600, ge=60, le=6 * 3600)
    # Defaults fit a free 512 MB cloud instance: more threads/features/frames run it out of memory.
    colmap_threads: int = Field(default=2, ge=1, le=64)
    colmap_max_features: int = Field(default=4096, ge=1024, le=16384)

    # Optional remote COLMAP worker (modal_scan.py). Both set → the reconstruct stage runs there instead of locally.
    scan_remote_url: str = ""
    scan_remote_key: str = ""

    scan_max_frames: int = Field(default=80, ge=20, le=600)
    scan_frame_max_side: int = Field(default=1024, ge=480, le=4096)
    scan_min_duration_s: float = Field(default=8.0, ge=1.0, le=60.0)
    scan_max_duration_s: float = Field(default=300.0, ge=10.0, le=1800.0)
    scan_min_short_side: int = Field(default=480, ge=144, le=2160)
    scan_max_video_mb: int = Field(default=500, ge=1, le=4096)
    scan_chunk_mb: int = Field(default=4, ge=1, le=32)
    scan_retention_hours: int = Field(default=72, ge=1, le=24 * 30)

    @property
    def max_video_bytes(self) -> int:
        # never larger than what the HTTP layer accepts per request (chunks are smaller anyway)
        return self.scan_max_video_mb * MB

    @property
    def chunk_bytes(self) -> int:
        return min(self.scan_chunk_mb * MB, get_settings().max_upload_bytes)


@lru_cache
def get_scan_settings() -> ScanSettings:
    return ScanSettings()
