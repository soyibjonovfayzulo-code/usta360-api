"""Errors raised by AI services. `code` is a stable machine string the app localizes; never secrets."""


class AiError(Exception):
    def __init__(self, status: int, code: str, log_detail: str = "") -> None:
        super().__init__(code)
        self.status = status
        self.code = code
        self.log_detail = log_detail  # server-side log only, never sent to the client


NOT_CONFIGURED = "ai_not_configured"
IMAGE_NOT_CONFIGURED = "image_not_configured"
BUSY = "ai_busy"
TIMEOUT = "ai_timeout"
UPSTREAM = "ai_upstream"
INVALID_OUTPUT = "ai_invalid_output"
REFUSED = "ai_refused"
RATE_LIMITED = "rate_limited"
BAD_IMAGE = "bad_image"
