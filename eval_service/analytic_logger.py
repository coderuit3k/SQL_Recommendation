import json
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

# Analytic evaluation logger
class AnalyticEvalLogger:
    """Write lightweight evaluation logs for ANALYTIC flow."""

    def __init__(self, log_dir: str = "backend/data/logs/evaluation") -> None:
        """
        Initialize the analytic evaluation logger.
        Args:
            log_dir: str - Directory to store evaluation logs
        Returns:
            None
        """
        
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)

    def log(
        self,
        *,
        user_query: str,
        sql_steps: Optional[Dict[str, Any]],
        df_result: Any,
        started_at: float,
        flow_name: str = "analytic",
    ) -> str:
        elapsed_ms = int((time.perf_counter() - started_at) * 1000)

        sql_text = ""
        if isinstance(sql_steps, dict):
            sql_text = str(sql_steps.get("sql", "") or "")

        row_count = 0
        col_count = 0
        has_data = False
        if df_result is not None:
            try:
                row_count = int(len(df_result))
                col_count = int(len(getattr(df_result, "columns", []) or []))
                has_data = row_count > 0
            except Exception:
                row_count = 0
                col_count = 0
                has_data = False

        payload = {
            "timestamp": datetime.utcnow().isoformat(),
            "flow": flow_name,
            "query": user_query,
            "metrics": {
                "elapsed_ms": elapsed_ms,
                "sql_generated": bool(sql_text),
                "sql_length": len(sql_text),
                "row_count": row_count,
                "column_count": col_count,
                "has_data": has_data,
            },
            "sql": sql_text,
        }

        ts = datetime.utcnow().strftime("%Y%m%d_%H%M%S_%f")
        out_file = self.log_dir / f"eval_metrics_analytic_{ts}.json"
        with out_file.open("w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        return str(out_file)
