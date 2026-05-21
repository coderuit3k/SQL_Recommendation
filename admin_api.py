from fastapi import FastAPI, HTTPException, Query
from core_router.registry import RouterRegistry
from core_router.taxonomy_router import TaxonomyRouter
from eval_service.store import EvalStore
from supabase_service.client import SupabaseClientFactory
from supabase_service.repository import SupabaseRepository

# Create FastAPI application
app = FastAPI(title="SQL Recommendation Admin API", version="1.0.0")

router_registry = RouterRegistry()
taxonomy_router = TaxonomyRouter()
eval_store = EvalStore()
supabase_repo = SupabaseRepository(SupabaseClientFactory.create())

# Get health status
@app.get("/health")
def health():
    return {
        "status": "ok",
        "service": "sql-recommendation-admin-api",
        "components": {
            "router_registry": "ready",
            "taxonomy_router": "ready",
            "eval_store": "ready",
        },
    }

# Get routes
@app.get("/routes")
def routes():
    route_items = [
        {
            "route_id": r.route_id,
            "intent": r.intent,
            "description": r.description,
            "target_flow": r.target_flow,
        }
        for r in router_registry.list_routes()
    ]
    return {
        "count": len(route_items),
        "routes": route_items,
    }

# Decide route
@app.get("/route/decide")
def route_decide(query: str, intent: str = Query(default="SEARCH")):
    decision = taxonomy_router.decide(user_query=query, intent=intent)
    telemetry = taxonomy_router.telemetry(decision)
    return {
        "input": {"query": query, "intent": intent},
        "decision": telemetry,
    }

# Get evaluation logs
@app.get("/eval/logs")
def eval_logs(limit: int = Query(default=20, ge=1, le=200)):
    logs = eval_store.list_logs(limit=limit)
    return {"count": len(logs), "logs": logs}

# Get evaluation log
@app.get("/eval/log")
def eval_log(path: str):
    try:
        data = eval_store.read_log(path)
        return data
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Log file not found")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Unable to read log: {e}")

# Get latest evaluation log
@app.get("/eval/latest")
def eval_latest():
    logs = eval_store.list_logs(limit=1)
    if not logs:
        raise HTTPException(status_code=404, detail="No evaluation logs found")
    try:
        data = eval_store.read_log(logs[0])
        return {"path": logs[0], "data": data}
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Unable to read latest log: {e}")

# Get Supabase status
@app.get("/supabase/status")
def supabase_status():
    return {
        "enabled": supabase_repo.enabled,
        "setup_sql": supabase_repo.ensure_tables_sql(),
    }

# Get Supabase query runs
@app.get("/supabase/query-runs")
def supabase_query_runs(limit: int = Query(default=20, ge=1, le=200)):
    if not supabase_repo.enabled:
        raise HTTPException(status_code=400, detail="Supabase is not configured")
    return {
        "count": limit,
        "items": supabase_repo.list_query_runs(limit=limit),
    }

# Get Supabase evaluation logs
@app.get("/supabase/evaluation-logs")
def supabase_evaluation_logs(limit: int = Query(default=20, ge=1, le=200)):
    if not supabase_repo.enabled:
        raise HTTPException(status_code=400, detail="Supabase is not configured")
    return {
        "count": limit,
        "items": supabase_repo.list_evaluation_logs(limit=limit),
    }