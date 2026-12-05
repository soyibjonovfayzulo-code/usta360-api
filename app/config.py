"""Settings loaded from backend/.env (pydantic-settings). Secrets never leave the server."""

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=BACKEND_DIR / ".env", env_file_encoding="utf-8", extra="ignore")

    usta_env: str = "development"
    usta_cors_origins: str = ""
    usta_max_upload_mb: int = Field(default=500, ge=1, le=4096)
    usta_storage_dir: str = "storage"

    anthropic_api_key: str = ""
    anthropic_model: str = ""
    # Free alternative: Google Gemini (aistudio.google.com). Used for AI Architect and AI Remont when set.
    gemini_api_key: str = ""
    gemini_model: str = ""

    image_api_url: str = ""
    image_api_key: str = ""
    # Free img2img for AI Remont: Cloudflare Workers AI (dash.cloudflare.com).
    cloudflare_account_id: str = ""
    cloudflare_api_token: str = ""

    scan_gpu_worker_url: str = ""
    scan_gpu_worker_token: str = ""

    auth_secret: str = ""
    sms_provider: str = ""
    sms_api_url: str = ""
    sms_login: str = ""
    sms_password: str = ""

    @property
    def storage_path(self) -> Path:
        p = Path(self.usta_storage_dir)
        return p if p.is_absolute() else BACKEND_DIR / p

    @property
    def cors_origins(self) -> list[str]:
        base = ["capacitor://localhost", "http://localhost", "https://localhost"]
        extra = [o.strip() for o in self.usta_cors_origins.split(",") if o.strip()]
        return base + extra

    @property
    def max_upload_bytes(self) -> int:
        return self.usta_max_upload_mb * 1024 * 1024

    def integrations(self) -> dict[str, dict[str, object]]:
        """Which integrations are configured — booleans only, never values."""
        return {
            "ai_text": {"configured": bool((self.anthropic_api_key and self.anthropic_model) or self.gemini_api_key)},
            "ai_image": {"configured": bool((self.image_api_url and self.image_api_key) or self.gemini_api_key or self.cloudflare_api_token)},
            "scan_local": {"configured": True, "detail": "opencv"},
            "scan_gpu": {"configured": bool(self.scan_gpu_worker_url)},
            "auth": {"configured": len(self.auth_secret) >= 32},
            "sms": {"configured": bool(self.sms_provider and self.sms_api_url and self.sms_login and self.sms_password)},
        }


@lru_cache
def get_settings() -> Settings:
    return Settings()
