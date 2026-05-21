import cohere
import logging
import os
from typing import Any, Dict, List
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

COHERE_API_KEY = os.getenv("COHERE_API_KEY", "")
COHERE_MODEL = os.getenv("COHERE_RERANK_MODEL", "rerank-v3.5")


def _client() -> cohere.ClientV2 | None:
    if not COHERE_API_KEY:
        return None
    return cohere.ClientV2(api_key=COHERE_API_KEY)


def rerank_results_from_db(query: str, documents: List[Dict[str, Any]], top_n: int = 50) -> List[Dict[str, Any]]:
    """Attach Cohere rerank score to candidate documents and return sorted list."""
    if not documents:
        return []

    top_n = max(1, min(top_n, len(documents)))
    client = _client()
    if client is None:
        logger.warning("[Rerank] Missing COHERE_API_KEY, fallback to RRF order")
        return documents[:top_n]

    document_texts = [str(doc.get("document_text", "")) for doc in documents]

    try:
        response = client.rerank(
            model=COHERE_MODEL,
            query=query,
            documents=document_texts,
            top_n=top_n,
        )

        reranked: List[Dict[str, Any]] = []
        for r in response.results:
            idx = int(r.index)
            if idx < 0 or idx >= len(documents):
                continue
            enriched = dict(documents[idx])
            enriched["cohere_score"] = float(r.relevance_score)
            reranked.append(enriched)

        return reranked
    except Exception as e:
        logger.exception("[Rerank] Cohere rerank failed: %s", e)
        return documents[:top_n]
