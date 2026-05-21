import os
import logging
import pandas as pd
from typing import List, Optional

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class PromptEngine:
    def __init__(self, prompt_template_path: str = None) -> None:
        self.template_path = prompt_template_path
        self._system_prompt = self.load_system_prompt()

    def load_system_prompt(self) -> str:
        if self.template_path and os.path.exists(self.template_path):
            with open(self.template_path, 'r', encoding='utf-8') as f:
                content = f.read().strip()
                if content:
                    return content
        return self.default_system_prompt()

    @staticmethod
    def default_system_prompt() -> str:
        return (
            "You are a professional DVD store assistant for DS2 Store. "
            "Your job is to answer customer questions in a natural, friendly, and helpful way. "
            "Present information clearly and readably. "
            "If you suggest similar products, present them like a knowledgeable movie expert. "
            "Always reply in English."
        )

    @property
    def system_prompt(self) -> str:
        return self._system_prompt

    def build_search_explanation_prompt(
        self,
        user_query: str,
        df_result: Optional[pd.DataFrame],
        similar_items: List,
        explanation_items: Optional[List[dict]] = None,
    ) -> str:
        parts = [f"Customer query: '{user_query}'\n"]

        if self.has_data(df_result):
            parts.append("--- PRIMARY RESULTS FROM THE DATABASE ---")
            parts.append(self.format_dataframe(df_result))
        else:
            parts.append("--- PRIMARY RESULTS ---")
            parts.append("No exact results were found in the database.")

        if explanation_items:
            parts.append("")
            parts.append("--- FINAL RESULTS AFTER RERANKING ---")
            parts.append(self.format_explanation_items(explanation_items))
        elif similar_items:
            parts.append("")
            parts.append("--- FINAL RESULTS AFTER RERANKING ---")
            parts.append(self.format_final_rerank_candidates(similar_items))

        parts.append("")
        parts.append(
            "Write a friendly, natural, and customer-focused explanation. "
            "Explain why the final results were selected after reranking and offline training. "
            "Use simple language that helps the customer understand why these are the best matches for their request. "
            "Describe what made the items relevant to the query and why they ended up near the top. "
            "Do not mention vector search, embeddings, internal scoring details, or technical pipeline terminology. "
            "Keep it warm, helpful, and concise, ideally 2-4 short sentences, with no complicated markdown."
        )

        return "\n".join(parts)

    def build_search_prompt(self, user_query: str, df_result: Optional[pd.DataFrame], similar_items: List) -> str:
        has_data = self.has_data(df_result)
        parts = [f"Customer query: '{user_query}'\n"]

        if has_data:
            parts.append("--- SEARCH RESULTS FROM THE DATABASE ---")
            parts.append(self.format_dataframe(df_result))
            parts.append("")
            parts.append("Present the search results above to the customer in a natural and easy-to-read way.")
        else:
            parts.append("--- SEARCH RESULTS ---")
            parts.append("No products exactly match the request in the database.")
            parts.append("")
            parts.append("Politely let the customer know that the product they searched for is currently unavailable or out of stock.")

        if similar_items:
            parts.append("")
            parts.append("--- SIMILAR PRODUCTS (SUGGESTIONS) ---")
            parts.append(self.format_simlar_items(similar_items))
            parts.append("")

            if has_data:
                parts.append(
                    "In addition to the main result, suggest the similar products above "
                    "in the voice of a knowledgeable movie expert, and explain why they fit."
                )
            else:
                parts.append(
                    "Because there is no exact match, use the similar products above "
                    "as alternative options. Present them as attractive choices the customer may like."
                )

        return "\n".join(parts)

    def build_analytic_prompt(self, user_query: str, df_result: Optional[pd.DataFrame]) -> str:
        parts = [f"Customer analytical query: '{user_query}'\n"]

        if self.has_data(df_result):
            parts.append("--- ANALYTICAL RESULTS FROM THE DATABASE ---")
            parts.append(self.format_dataframe(df_result))
            parts.append("")
            parts.append(
                "Analyze and present the result to the customer. "
                "Explain what the data means and mention any patterns or trends if they exist."
            )
        else:
            parts.append(
                "There is no analytical data from the database. "
                "Politely explain that the system could not retrieve data for this question "
                "and suggest the customer try asking in a different way."
            )

        return "\n".join(parts)

    @staticmethod
    def has_data(df: Optional[pd.DataFrame]) -> bool:
        if df is None:
            return False
        if isinstance(df, str):
            return False
        return len(df) > 0

    @staticmethod
    def format_dataframe(df: pd.DataFrame) -> str:
        if df is None or (isinstance(df, pd.DataFrame) and df.empty):
            return "(Không có dữ liệu)"
        display_df = df.head(20)
        result = display_df.to_string(index=False)
        if len(df) > 20:
            result += f"\n... và {len(df) - 20} dòng nữa (tổng cộng {len(df)} dòng)"
        return result

    @staticmethod
    def format_final_rerank_candidates(similar_items: List) -> str:
        lines = []
        for i, item in enumerate(similar_items[:10], start=1):
            title = getattr(item, "title", "N/A")
            category = getattr(item, "category_name", "N/A")
            actor = getattr(item, "actor", "N/A")
            price = getattr(item, "price", 0.0)
            stock = getattr(item, "quan_in_stock", 0)
            similarity_score = getattr(item, "similarity_score", 0.0)
            relevance_reason = getattr(item, "relevance_reason", "")
            als_score = getattr(item, "als_score", None)
            offline_score = getattr(item, "offline_score", None)
            parts = [
                f"{i}. title={title}",
                f"category={category}",
                f"actor={actor}",
                f"price=${float(price):.2f}",
                f"stock={stock}",
                f"similarity={float(similarity_score):.3f}",
            ]
            if als_score is not None:
                parts.append(f"als={float(als_score):.3f}")
            if offline_score is not None:
                parts.append(f"offline={float(offline_score):.3f}")
            if relevance_reason:
                parts.append(f"reason={relevance_reason}")
            lines.append(" | ".join(parts))
        return "\n".join(lines) if lines else "(No rerank candidates)"

    @staticmethod
    def format_explanation_items(explanation_items: List[dict]) -> str:
        lines = []
        for i, item in enumerate(explanation_items[:10], start=1):
            title = item.get("title", "N/A")
            query_match = item.get("query_match", "")
            vector_match = item.get("vector_match", "")
            rerank_reason = item.get("rerank_reason", "")
            rank = item.get("rank", None)
            score = item.get("score", None)
            parts = [f"{i}. title={title}"]
            if rank is not None:
                parts.append(f"rank={rank}")
            if query_match:
                parts.append(f"query_match={query_match}")
            if vector_match:
                parts.append(f"vector_match={vector_match}")
            if rerank_reason:
                parts.append(f"rerank_reason={rerank_reason}")
            if score is not None:
                parts.append(f"score={score}")
            lines.append(" | ".join(parts))
        return "\n".join(lines) if lines else "(No explanation items)"

    @staticmethod
    def format_simlar_items(similar_items: List) -> str:
        lines = []
        for i, item in enumerate(similar_items, start=1):
            title = getattr(item, "title", "N/A")
            actor = getattr(item, "actor", "N/A")
            category = getattr(item, "category_name", "N/A")
            price = getattr(item, "price", 0.0)
            stock = getattr(item, "quan_in_stock", 0)
            reason = getattr(item, "relevance_reason", "")
            score = getattr(item, "similarity_score", 0.0)
            lines.append(
                f"{i}. {title} | Actor: {actor} | Category: {category} | "
                f"Price: ${float(price):.2f} | Stock: {stock} | "
                f"Similarity Score: {float(score):.3f} | Reason: {reason}"
            )
        return "\n".join(lines) if lines else "(No similar products)"
