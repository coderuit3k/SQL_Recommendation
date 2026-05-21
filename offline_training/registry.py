import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List


def _safe_float(x: Any) -> float:
    try:
        return float(x)
    except Exception:
        return 0.0


def gate_metrics(metrics: Dict[str, Any], min_precision: float = 0.01, min_ndcg: float = 0.03) -> Dict[str, Any]:
    p = _safe_float(metrics.get("precision_at_10", metrics.get("precision", 0.0)))
    n = _safe_float(metrics.get("ndcg_at_10", metrics.get("ndcg", 0.0)))
    checks = {
        "precision_at_10": {"value": p, "threshold": min_precision, "passed": p >= min_precision},
        "ndcg_at_10": {"value": n, "threshold": min_ndcg, "passed": n >= min_ndcg},
    }
    approved = all(v["passed"] for v in checks.values())
    return {"approved": approved, "checks": checks}


def write_registry_manifest(
    *,
    output_dir: str,
    metrics: Dict[str, Any],
    feature_cols: List[str],
    model_path: str,
    mappings_path: str,
    als_lookup_path: str = "",
    dynamic_weights: Dict[str, float] | None = None,
    notes: str = "offline-training release",
) -> str:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    gate = gate_metrics(metrics)
    version = datetime.utcnow().strftime("%Y%m%d_%H%M%S")

    manifest = {
        "version": version,
        "created_at": datetime.utcnow().isoformat(),
        "approved": gate["approved"],
        "gate": gate,
        "artifacts": {
            "model_path": model_path,
            "mappings_path": mappings_path,
            "als_lookup_path": als_lookup_path,
            "feature_cols": feature_cols,
        },
        "metrics": metrics,
        "dynamic_weights": dynamic_weights or {},
        "notes": notes,
    }

    manifest_path = out / f"registry_manifest_{version}.json"
    with manifest_path.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    latest_path = out / "latest.json"
    with latest_path.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    return str(manifest_path)
