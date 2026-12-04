from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import List

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Runtime configuration loaded from environment variables / `.env`."""

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    data_dir: Path = Field(default=Path("data"), alias="DATA_DIR")
    model_weights_path: Path = Field(
        default=Path("backend/artifacts/resnet_t2_best.pt"), alias="MODEL_WEIGHTS_PATH"
    )
    preprocess_config_path: Path = Field(
        default=Path("backend/artifacts/preprocessing_config.json"),
        alias="PREPROCESS_CONFIG_PATH",
    )
    metrics_json_path: Path = Field(
        default=Path("backend/artifacts/test_metrics.json"), alias="METRICS_JSON_PATH"
    )

    api_host: str = Field(default="0.0.0.0", alias="API_HOST")
    api_port: int = Field(default=8000, ge=1, le=65535, alias="API_PORT")
    cors_origins: str = Field(default="http://localhost:3000", alias="CORS_ORIGINS")

    @field_validator(
        "data_dir",
        "model_weights_path",
        "preprocess_config_path",
        "metrics_json_path",
        mode="after",
    )
    @classmethod
    def _resolve_against_root(cls, value: Path) -> Path:
        return value if value.is_absolute() else (PROJECT_ROOT / value).resolve()

    @property
    def cors_origins_list(self) -> List[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]

    @property
    def raw_data_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def processed_data_dir(self) -> Path:
        return self.data_dir / "processed"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
