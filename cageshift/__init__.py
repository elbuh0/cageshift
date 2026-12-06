"""cageshift — does an anti-drone screen break a frozen vision model's tank / not-tank call?"""
from pathlib import Path
import yaml

__version__ = "1.0.0"


def load_config(path: str | Path = None) -> dict:
    path = Path(path) if path else Path(__file__).resolve().parent.parent / "config.yaml"
    with open(path) as f:
        return yaml.safe_load(f)
