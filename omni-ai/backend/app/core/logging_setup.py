import logging
from logging.handlers import RotatingFileHandler

from app.core.config import get_settings


def setup_logging() -> None:
    root = logging.getLogger()
    if any(getattr(h, "_omni", False) for h in root.handlers):
        return
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s | %(message)s")
    console = logging.StreamHandler()
    console.setFormatter(fmt)
    console._omni = True  # type: ignore[attr-defined]
    file = RotatingFileHandler(
        get_settings().log_dir / "omniai.log", maxBytes=2_000_000, backupCount=3, encoding="utf-8"
    )
    file.setFormatter(fmt)
    file._omni = True  # type: ignore[attr-defined]
    root.setLevel(logging.INFO)
    root.addHandler(console)
    root.addHandler(file)
