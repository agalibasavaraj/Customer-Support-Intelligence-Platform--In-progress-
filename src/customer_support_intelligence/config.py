from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATABASE_URL = f"sqlite:///{(PROJECT_ROOT / 'data' / 'customer_support.db').as_posix()}"
DEFAULT_MODEL_VERSION = "1.0.1"


@dataclass(frozen=True)
class Settings:
    database_url: str = DEFAULT_DATABASE_URL
    data_dir: Path = PROJECT_ROOT / "data"
    model_dir: Path = PROJECT_ROOT / "models"

    @classmethod
    def from_environment(cls) -> "Settings":
        return cls(
            database_url=os.environ.get("CSI_DATABASE_URL", DEFAULT_DATABASE_URL),
            data_dir=Path(os.environ.get("CSI_DATA_DIR", PROJECT_ROOT / "data")),
            model_dir=Path(os.environ.get("CSI_MODEL_DIR", PROJECT_ROOT / "models")),
        )

