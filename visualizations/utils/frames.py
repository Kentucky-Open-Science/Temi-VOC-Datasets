from __future__ import annotations

from pathlib import Path
from typing import Optional

from PIL import Image

from .loader import FRAMES_DIR


def frame_path(name: str, frames_dir: Optional[Path] = None) -> Path:
    base = Path(frames_dir) if frames_dir is not None else FRAMES_DIR
    return base / name


def load_thumbnail(name: str, size: int = 128, frames_dir: Optional[Path] = None) -> Optional[Image.Image]:
    p = frame_path(name, frames_dir)
    if not p.exists():
        return None
    img = Image.open(p).convert("RGB")
    img.thumbnail((size, size))
    return img
