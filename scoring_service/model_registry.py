import json
from pathlib import Path
from typing import Any, Dict, Optional


def load_latest_registry(registry_dir: str = "offline_training/artifacts/registry") -> Optional[Dict[str, Any]]:
    latest = Path(registry_dir) / "latest.json"
    if not latest.exists():
        return None
    with latest.open("r", encoding="utf-8") as f:
        return json.load(f)


def is_model_approved(registry: Optional[Dict[str, Any]]) -> bool:
    if not registry:
        return False
    return bool(registry.get("approved", False))
