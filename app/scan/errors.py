"""Machine-readable Smart Scan error codes (the app maps each code to a translated message)."""


class PipelineError(Exception):
    """A pipeline stage failed for a reason the user can act on."""

    def __init__(self, code: str, detail: str = "") -> None:
        super().__init__(f"{code}: {detail}" if detail else code)
        self.code = code
        self.detail = detail


class JobCancelled(Exception):
    """Raised inside the pipeline when the user cancelled the job."""


UNSUPPORTED_CONTAINER = "UNSUPPORTED_CONTAINER"
VIDEO_UNREADABLE = "VIDEO_UNREADABLE"
VIDEO_TOO_SHORT = "VIDEO_TOO_SHORT"
VIDEO_TOO_LONG = "VIDEO_TOO_LONG"
VIDEO_RESOLUTION_TOO_LOW = "VIDEO_RESOLUTION_TOO_LOW"
TOO_FEW_SHARP_FRAMES = "TOO_FEW_SHARP_FRAMES"
TOO_LITTLE_TEXTURE = "TOO_LITTLE_TEXTURE"
RECONSTRUCTION_ENGINE_MISSING = "RECONSTRUCTION_ENGINE_MISSING"
RECONSTRUCTION_FAILED = "RECONSTRUCTION_FAILED"
RECONSTRUCTION_TIMEOUT = "RECONSTRUCTION_TIMEOUT"
INSUFFICIENT_GEOMETRY = "INSUFFICIENT_GEOMETRY"
SCALE_REFERENCE_UNAVAILABLE = "SCALE_REFERENCE_UNAVAILABLE"
SERVER_RESTARTED = "SERVER_RESTARTED"
INTERNAL_ERROR = "INTERNAL_ERROR"
