import os
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

_ON_VERCEL = bool(os.environ.get("VERCEL"))


class Settings(BaseSettings):
    """Application configuration loaded from environment variables / .env."""

    app_name: str = "Agentic AI Disaster Assessment & Emergency Response System"
    api_prefix: str = "/api/v1"

    # Never hardcode production credentials; override via .env
    database_url: str = "sqlite:////tmp/disaster_dev.db" if _ON_VERCEL else "sqlite:///./disaster_dev.db"
    upload_dir: Path = Path("/tmp/uploads") if _ON_VERCEL else Path("./uploads")
    output_dir: Path = Path("/tmp/outputs") if _ON_VERCEL else Path("./outputs")

    openai_api_key: str = ""
    llm_model: str = "gpt-4o-mini"
    yolo_weights: str = "yolov8n.pt"
    visdrone_weights: str = ""
    floodnet_weights: str = ""
    xbd_weights: str = ""
    georef_target_mpe_meters: float = 10.0
    cors_origins: str = "http://localhost:5173"

    # Request hardening. All limits are checked before media/AI processing.
    max_upload_mb: int = Field(100, ge=1, le=4096)
    max_metadata_kb: int = Field(16, ge=1, le=1024)
    max_layer_mb: int = Field(25, ge=1, le=512)
    docs_enabled: bool = True

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]


settings = Settings()
