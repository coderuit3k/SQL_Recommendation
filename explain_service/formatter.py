from typing import Any, Dict, List


class ExplainService:
    """Produce concise, UI-friendly explanation summaries."""

    @staticmethod
    def summarize(explanations: List[Dict[str, Any]]) -> str:
        if not explanations:
            return "No explanations provided."

        lines = []
        for idx, ex in enumerate(explanations[:3], start=1):
            title = ex.get("title", "N/A")
            reason = ex.get("reason", "Similar content")
            query_match = ex.get("query_match", "")
            rerank_reason = ex.get("rerank_reason", "")
            score = ex.get("score")

            sentence_parts = [f"{idx}. {title} was selected because {reason}."]
            if query_match:
                sentence_parts.append(f"It matches the customer request in this way: {query_match}.")
            if rerank_reason:
                sentence_parts.append(f"It ranked well after reranking because {rerank_reason}.")
            if score is not None:
                sentence_parts.append(f"Final confidence score: {score}.")
            lines.append(" ".join(sentence_parts))
        return "\n".join(lines)
