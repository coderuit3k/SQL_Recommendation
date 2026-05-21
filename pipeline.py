import os
import re
import time
import concurrent.futures
import logging
from dotenv import load_dotenv
from llm_core.llm_generator import LLMConfig, LLMType
from insight_intention.insight_reader import InsightReader
from sql_models.generator import SQLGenerator
from sql_models.executor import SQLExecutor, DatabaseInfor, DialectType
from search.manager import SearchManager
from recommendation.manager import Manager
from core_router.registry import RouterRegistry
from core_router.taxonomy_router import TaxonomyRouter
from scoring_service.service import ScoringService
from eval_service.analytic_logger import AnalyticEvalLogger
from supabase_service.client import SupabaseClientFactory
from supabase_service.repository import SupabaseRepository, build_query_run_payload, parse_eval_file

# Load environment variables
load_dotenv()

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class PipelineOrchestrator:
    """
    Main orchestrator that coordinates intent detection, SQL generation,
    retrieval, and response synthesis.

    Usage:
        pipeline = PipelineOrchestrator()
        result = pipeline.run("Search for action movies under $20")
        logger.info("Pipeline result: %s", result)
    """

    def __init__(
        self,
        db_path: str = "db2/ds2.db",
        metadata_path: str = "db2/metadata.json",
        model_path: str = None,
        openai_api_key: str = None,
        openai_model_name: str = None,
    ):
        # --- Config ---
        self._db_path = db_path
        api_key = openai_api_key or os.getenv("OPENAI_API_KEY", "").strip()
        model_name = (openai_model_name or os.getenv("OPENAI_MODEL_NAME", "")).strip()

        if not api_key:
            raise ValueError("OPENAI_API_KEY not found! Set it in .env or pass directly.")

        self._llm_config = LLMConfig(
            llm_type=LLMType.OPENAI,
            api_key=api_key,
            model_name=model_name,
        )

        logger.info("[Pipeline] Initializing InsightReader...")
        self._insight_reader = InsightReader(self._llm_config)

        logger.info("[Pipeline] Initializing Module 1 (Text-to-SQL)...")
        self._schema_summary, self._db_id, self._schema_data = self._load_schema(metadata_path)

        if model_path is None:
            model_path = os.path.join(os.getcwd(), "sql_models", "Qwen2.5_Coder_3B_Instruct")
        self._sql_generator = SQLGenerator(model_path)

        self._db_infor = DatabaseInfor(
            dialect_type=DialectType.SQLITE,
            config={"database_path": db_path},
        )
        self._sql_executor = SQLExecutor(connection_string=self._db_infor.get_connection_string)

        logger.info("[Pipeline] Initializing Flow 2 (RAG Retrieval)...")
        self._flow2 = SearchManager()
        self._flow2.ensure_index(db_path)

        logger.info("[Pipeline] Initializing Core Router + Taxonomy Router...")
        self._router_registry = RouterRegistry()
        self._taxonomy_router = TaxonomyRouter()

        logger.info("[Pipeline] Initializing Scoring and Eval services...")
        scoring_config_path = os.path.join("recommendation", "scoring_config.json")
        self._scoring_service = ScoringService(config_path=scoring_config_path)
        self._analytic_eval_logger = AnalyticEvalLogger()

        logger.info("[Pipeline] Initializing Supabase persistence...")
        self._supabase_repo = SupabaseRepository(SupabaseClientFactory.create())

        logger.info("[Pipeline] Initializing Module 2 (Response Synthesizer)...")
        prompt_path = os.path.join("recommendation", "prompt.txt")
        self._manager = Manager(llm_config=self._llm_config, prompt_template_path=prompt_path)

        logger.info("[Pipeline] Initialization completed. Database: %s", self._db_id)

    def run(self, user_query: str) -> dict:
        """
        Run the full pipeline.

        Returns:
            dict with keys:
            - intent: SEARCH | ANALYTIC
            - answer: natural language answer
            - df_result: DataFrame (if available)
            - similar_items: List[ProductContext] (if available)
            - sql_steps: Dict from Module 1 (if available)
        """
        logger.info("%s", "=" * 60)
        logger.info("[Pipeline] User query: %s", user_query)
        logger.info("%s", "=" * 60)

        cached = self._load_cached_result(user_query)
        if cached is not None:
            logger.info("[Pipeline] Cache hit from Supabase query_runs; returning cached response")
            return cached

        logger.info("[Pipeline] Step 1: Intent classification...")
        intent = self._insight_reader.classify(user_query)
        logger.info("[Pipeline] Intent = %s", intent)

        decision = self._taxonomy_router.decide(user_query=user_query, intent=intent)
        route = self._router_registry.get(decision.route_id)
        telemetry = self._taxonomy_router.telemetry(decision)

        if route and route.target_flow == "analytic_flow":
            result = self._run_analytic(user_query, intent)
        else:
            result = self._run_search(user_query, "SEARCH")

        result["router"] = {
            "decision": telemetry,
            "available_routes": [r.route_id for r in self._router_registry.list_routes()],
        }

        self._persist_run(user_query=user_query, result=result)
        return result

    def _run_analytic(self, user_query: str, intent: str) -> dict:
        """ANALYTIC flow: Module 1 -> DataFrame -> Module 2 -> Answer."""
        started_at = time.perf_counter()

        logger.info("[Pipeline] Step 2: Running Module 1 (Text-to-SQL)...")
        sql_steps, df_result = self._execute_module1(user_query)

        logger.info("[Pipeline] Step 3: Running Module 2 (Response Synthesizer)...")
        answer = self._manager.synthesize_analytic_response(user_query=user_query, df_result=df_result)

        evaluation_log = self._analytic_eval_logger.log(
            user_query=user_query,
            sql_steps=sql_steps,
            df_result=df_result,
            started_at=started_at,
            flow_name="analytic",
        )

        return {
            "intent": intent,
            "answer": answer,
            "df_result": df_result,
            "similar_items": [],
            "sql_steps": sql_steps,
            "explanations": [],
            "evaluation_log": evaluation_log,
            "scoring_config": {},
            "explanation_summary": "",
        }

    def _run_search(self, user_query: str, intent: str) -> dict:
        """SEARCH flow: Module 1 + Flow 2 (parallel) -> Module 2 -> Answer."""
        requested_k = self._extract_requested_limit(user_query, default_k=5, max_k=10)
        logger.info("[Pipeline] Step 2: Running Module 1 + Flow 2 in parallel... requested_k=%s", requested_k)

        df_result = None
        sql_steps = None
        similar_items = []

        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
            future_module1 = executor.submit(self._execute_module1, user_query)
            future_flow2 = executor.submit(self._flow2.retrieve, user_query)

            try:
                sql_steps, df_result = future_module1.result(timeout=120)
                row_count = len(df_result) if hasattr(df_result, "__len__") else "N/A"
                logger.info("[Pipeline] Module 1 completed. Rows = %s", row_count)
            except Exception:
                logger.exception("[Pipeline] Module 1 failed during parallel execution")

            try:
                similar_items = future_flow2.result(timeout=60)
                logger.info("[Pipeline] Flow 2 completed. Similar items = %d", len(similar_items))
            except Exception:
                logger.exception("[Pipeline] Flow 2 failed during parallel execution")

        logger.info("[Pipeline] Step 3: Running scoring + ranking + explanation...")
        if df_result is not None and hasattr(df_result, "__len__"):
            requested_k = max(1, min(10, len(df_result)))

        flow_output = self._scoring_service.score_and_rank(user_query=user_query, retrieval_items=similar_items, top_k=requested_k)
        flow_output.setdefault("stage_policy", {"rerank_k": 10, "final_k": requested_k})
        ranked_items = flow_output.get("ranked_items", [])
        explanation_payload = flow_output.get("explanations", [])
        evaluation_log = flow_output.get("evaluation_log")

        logger.info("[Pipeline] Step 4: Running Module 2 (Response Synthesizer)...")
        answer = self._manager.synthesize_search_response(
            user_query=user_query,
            df_result=df_result,
            similar_items=ranked_items,
            explanations=explanation_payload,
        )
        if not answer or not answer.strip():
            answer = "We selected the final results based on your query and the final reranked output from the recommendation pipeline."

        # For SEARCH route, always show the LLM explanation built from final reranked results.
        explanation_summary = answer

        return {
            "intent": intent,
            "answer": answer,
            "df_result": df_result,
            "similar_items": ranked_items,
            "sql_steps": sql_steps,
            "explanations": explanation_payload,
            "evaluation_log": evaluation_log,
            "scoring_config": flow_output.get("scoring_config", {}),
            "explanation_summary": explanation_summary,
            "model_source": flow_output.get("model_source", "optimized_decision_scoring_flow"),
            "model_registry": flow_output.get("model_registry", {}),
            "offline_features": flow_output.get("offline_features", {}),
            "stage_timings_ms": flow_output.get("stage_timings_ms", {}),
        }

    def _execute_module1(self, user_query: str):
        """Run Module 1: schema-linking -> generate SQL -> semantic guard -> execute."""
        if not self._sql_executor.connect_database():
            logger.error("[Pipeline] Database connection failed")
            return None, None

        try:
            narrowed_schema = self._narrow_schema_for_query(user_query)
            gen_result = self._sql_generator.generate(user_query, narrowed_schema)
            sql_query = gen_result.get("sql", "N/A")
            logger.info("[Pipeline] SQL: %s", sql_query)

            if not self._is_sql_semantically_aligned(user_query, sql_query):
                logger.warning("[Pipeline] SQL not semantically aligned. Regenerating with guard prompt...")
                guarded_question = (
                    user_query
                    + "\n\nMandatory constraint: SQL must fully reflect all filtering conditions in the question"
                    + " (e.g., price below/above, category, actor, quantity)."
                )
                regen_result = self._sql_generator.generate(guarded_question, narrowed_schema)
                regen_sql = regen_result.get("sql", "N/A")
                if self._is_sql_semantically_aligned(user_query, regen_sql):
                    gen_result = regen_result
                    sql_query = regen_sql
                    logger.info("[Pipeline] Regenerated SQL: %s", sql_query)

            df_result = self._sql_executor.execute_query(sql_query)
            return gen_result, df_result
        except Exception:
            logger.exception("[Pipeline] Module 1 execution failed")
            return None, None
        finally:
            self._sql_executor.close_connection()

    @staticmethod
    def _load_schema(filepath: str):
        """Load rich schema summary from metadata.json."""
        import json

        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)

        db_name = data.get("database_name", "ds2")
        summary = PipelineOrchestrator._build_schema_summary(data)
        return summary, db_name, data

    @staticmethod
    def _build_schema_summary(schema_data: dict, table_filter: set | None = None) -> str:
        db_name = schema_data.get("database_name", "ds2")
        summary = f"Database Schema for '{db_name}' with Rich Descriptions:\n\n"

        tables = schema_data.get("schemas", [])[0].get("tables", [])
        for table in tables:
            t_name = table["table_name"]
            if table_filter is not None and t_name not in table_filter:
                continue

            t_desc = table.get("description", "")
            summary += f"Table [{t_name}]: {t_desc}\n"

            for col in table.get("columns", []):
                c_name = col["name"]
                c_type = col.get("type", "unknown")
                c_desc = col.get("description", "")
                summary += f"  - {c_name} ({c_type}): {c_desc}\n"

                if "value" in col:
                    val_mapping = ", ".join([f"'{k}'={v}" for k, v in col["value"].items()])
                    summary += f"      (Value Map: {val_mapping})\n"

            pks = table.get("primary_key", [])
            if pks:
                summary += f"  => Primary Key: {', '.join(pks)}\n"

            bls = table.get("business_logic", [])
            if bls:
                summary += f"  => Business Rules: {'; '.join(bls)}\n"
            summary += "\n"

        relations = schema_data.get("relations", [])
        if relations:
            summary += "Relationships (Foreign Keys):\n"
            for rel in relations:
                t1, c1 = rel["source_table"], rel["source_column"]
                t2, c2 = rel["target_table"], rel["target_column"]
                if table_filter is None or (t1 in table_filter and t2 in table_filter):
                    summary += f"- {t1}.{c1} = {t2}.{c2}\n"

        return summary

    def _narrow_schema_for_query(self, user_query: str) -> str:
        """Simple keyword-based schema linking to narrow SQL generation context."""
        q = user_query.lower()
        tables = self._schema_data.get("schemas", [])[0].get("tables", [])

        selected = set()
        for table in tables:
            t_name = table.get("table_name", "")
            t_desc = (table.get("description") or "").lower()

            if t_name.lower() in q or any(tok in q for tok in t_name.lower().split("_")):
                selected.add(t_name)
                continue

            if t_desc and any(word in t_desc for word in q.split() if len(word) > 2):
                selected.add(t_name)
                continue

            for col in table.get("columns", []):
                col_name = (col.get("name") or "").lower()
                col_desc = (col.get("description") or "").lower()
                if col_name in q or any(tok in q for tok in col_name.split("_")):
                    selected.add(t_name)
                    break
                if col_desc and any(word in col_desc for word in q.split() if len(word) > 2):
                    selected.add(t_name)
                    break

        if not selected:
            return self._schema_summary

        relations = self._schema_data.get("relations", [])
        expanded = set(selected)
        for rel in relations:
            s, t = rel["source_table"], rel["target_table"]
            if s in selected or t in selected:
                expanded.add(s)
                expanded.add(t)

        return self._build_schema_summary(self._schema_data, table_filter=expanded)

    def _load_cached_result(self, user_query: str) -> dict | None:
        try:
            row = self._supabase_repo.get_latest_query_run_by_query(user_query)
            if not row:
                return None

            intent = row.get("intent") or "SEARCH"
            answer = row.get("answer") or ""
            explanation_summary = row.get("explanation_summary") or answer or ""
            explanations = row.get("explanations") or []
            scoring_config = row.get("scoring_config") or {}
            router = row.get("router") or {}
            result_preview = row.get("result_preview") or []
            sql_query = row.get("sql_query")

            eval_row = self._supabase_repo.get_latest_evaluation_log_by_query(user_query)
            eval_payload = eval_row.get("evaluation_payload") if isinstance(eval_row, dict) else {}
            eval_items = eval_payload.get("items") if isinstance(eval_payload, dict) else []

            reconstructed = {
                "intent": intent,
                "answer": answer,
                "df_result": None,
                "similar_items": [],
                "sql_steps": {"sql": sql_query} if sql_query else None,
                "explanations": explanations if isinstance(explanations, list) else [],
                "evaluation_log": None,
                "scoring_config": scoring_config if isinstance(scoring_config, dict) else {},
                "explanation_summary": explanation_summary,
                "router": {
                    "decision": {},
                    "available_routes": [r.route_id for r in self._router_registry.list_routes()],
                    "cached": True,
                    "cache_source": "supabase.query_runs",
                    "cached_at": row.get("created_at"),
                    "cached_query_run_id": row.get("id"),
                },
                "supabase_persistence": {
                    "enabled": self._supabase_repo.enabled,
                    "query_run": {"ok": True, "reason": "cache_hit", "id": row.get("id")},
                    "evaluation_log": {"ok": False, "reason": "cache_hit_skip"},
                    "error": None,
                },
            }

            # Rehydrate SEARCH results from stored recommended results first, fallback to preview.
            recommended_from_metadata = []
            metadata = row.get("metadata") if isinstance(row.get("metadata"), dict) else {}
            if isinstance(metadata, dict):
                recommended_from_metadata = metadata.get("recommended_results") or []

            if intent == "SEARCH":
                if isinstance(eval_items, list) and eval_items:
                    reconstructed["similar_items"] = [
                        {
                            "title": p.get("title") or "Untitled item",
                            "actor": p.get("actor") or "Unknown",
                            "category_name": p.get("category_name") or "Unknown",
                            "price": p.get("price") or 0,
                            "stock": p.get("quan_in_stock"),
                            "reason": p.get("relevance_reason") or "Matched to your query.",
                            "tags": [],
                        }
                        for p in eval_items
                        if isinstance(p, dict)
                    ]
                elif isinstance(recommended_from_metadata, list) and recommended_from_metadata:
                    reconstructed["similar_items"] = [
                        {
                            "title": p.get("title") or p.get("product_name") or "Untitled item",
                            "category_name": p.get("category_name") or p.get("category") or "Unknown",
                            "price": p.get("price") or 0,
                            "stock": p.get("stock") or p.get("availability") or "Unknown",
                            "reason": p.get("reason") or p.get("explanation") or "Matched to your query.",
                            "tags": p.get("tags") or [],
                        }
                        for p in recommended_from_metadata
                        if isinstance(p, dict)
                    ]
                elif isinstance(result_preview, list):
                    reconstructed["similar_items"] = [
                        {
                            "title": p.get("title") or p.get("product_name") or "Untitled item",
                            "category_name": p.get("category_name") or p.get("category") or "Unknown",
                            "price": p.get("price") or 0,
                            "stock": p.get("stock") or p.get("availability") or "Unknown",
                            "reason": p.get("reason") or p.get("explanation") or "Matched to your query.",
                            "tags": p.get("tags") or [],
                        }
                        for p in result_preview
                        if isinstance(p, dict)
                    ]

            # Keep analytic data lightweight for cached replay
            if intent == "ANALYTIC" and isinstance(result_preview, list):
                reconstructed["cached_dataframe_preview"] = result_preview

            return reconstructed
        except Exception:
            logger.exception("[Pipeline] Cache lookup failed; continuing with fresh run")
            return None

    def _persist_run(self, user_query: str, result: dict) -> None:
        status = {
            "enabled": self._supabase_repo.enabled,
            "query_run": None,
            "evaluation_log": None,
            "error": None,
        }
        result["supabase_persistence"] = status

        try:
            if not self._supabase_repo.enabled:
                status["error"] = "Supabase client disabled (missing env or initialization failed)"
                logger.warning("[Pipeline] Supabase persistence skipped: client disabled")
                return

            query_payload = build_query_run_payload(result=result, user_query=user_query)
            query_resp = self._supabase_repo.save_query_run(query_payload)
            status["query_run"] = query_resp

            eval_path = result.get("evaluation_log")
            eval_payload = parse_eval_file(eval_path) if eval_path else None
            if eval_payload:
                flow = str(eval_payload.get("flow") or result.get("intent", "unknown")).lower()
                eval_resp = self._supabase_repo.save_evaluation_log(
                    flow=flow,
                    user_query=user_query,
                    evaluation_payload=eval_payload,
                    source_path=eval_path,
                )
                status["evaluation_log"] = eval_resp
            else:
                status["evaluation_log"] = {"ok": False, "reason": "no_eval_payload"}

            logger.info("[Pipeline] Supabase persistence result: %s", status)
        except Exception as e:
            status["error"] = str(e)
            logger.exception("[Pipeline] Supabase persistence failed")

    @staticmethod
    def _extract_requested_limit(user_query: str, default_k: int = 5, max_k: int = 10) -> int:
        q = user_query.lower()
        patterns = [
            r"\blimit\s*(\d+)\b",
            r"\btop\s*(\d+)\b",
            r"\b(?:show|return|give|recommend)\s*(\d+)\b",
            r"\b(\d+)\s*(?:results|items|products|movies)\b",
        ]
        for p in patterns:
            m = re.search(p, q)
            if m:
                try:
                    val = int(m.group(1))
                    return max(1, min(max_k, val))
                except Exception:
                    pass
        return default_k

    @staticmethod
    def _is_sql_semantically_aligned(user_query: str, sql_query: str) -> bool:
        if not sql_query or sql_query == "N/A":
            return False

        q = user_query.lower()
        s = sql_query.lower()

        checks = []
        if re.search(r"(below|less than|<)\s*\d+", q):
            checks.append("<" in s or "<=" in s)
        if re.search(r"(above|greater than|>)\s*\d+", q):
            checks.append(">" in s or ">=" in s)
        if "category" in q:
            checks.append("category" in s)
        if "actor" in q:
            checks.append("actor" in s)
        if any(k in q for k in ["how many", "total", "average", "highest", "lowest", "count"]):
            checks.append(any(fn in s for fn in ["count(", "sum(", "avg(", "max(", "min("]))

        return all(checks) if checks else True


if __name__ == "__main__":
    logger.info("%s", "=" * 60)
    logger.info("DS2 STORE — Text-to-SQL + Recommendation Pipeline")
    logger.info("%s", "=" * 60)

    pipeline = PipelineOrchestrator()

    test_queries = [
        "Find Action movies priced below $20",
        "Which actor has the highest revenue in the Comedy category?",
        "Which movie is the best seller?",
    ]

    for query in test_queries:
        result = pipeline.run(query)
        logger.info("%s", "─" * 60)
        logger.info("Intent: %s", result["intent"])
        logger.info("Answer:\n%s", result["answer"])
        if result.get("similar_items"):
            logger.info("Similar items (%d):", len(result["similar_items"]))
            for item in result["similar_items"]:
                logger.info("- %s (%s) - $%.2f", item.title, item.category_name, item.price)
        logger.info("%s", "─" * 60)
